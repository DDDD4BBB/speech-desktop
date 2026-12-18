"""Stateful GigaAM-v4 ASR on OpenVINO GPU, from a file or a live microphone."""
import argparse
import json
import signal
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import openvino as ov
import sounddevice as sd
import torch

from example import DATA, ROOT, RATE, compile_gpu, load_checkpoint


class ExportMethod(torch.nn.Module):
    def __init__(self, model, method):
        super().__init__()
        self.model = model
        self.method = method

    def forward(self, *inputs):
        return getattr(self.model, self.method)(*inputs)


class GPUSession:
    """Expose an OpenVINO graph through the interface used by GigaAM streaming."""
    def __init__(self, compiled, names, *, ctc=False):
        self.compiled = compiled
        self.ctc = ctc
        self.inputs = [
            SimpleNamespace(name=name, shape=list(port.shape),
                            type="tensor(float)" if port.element_type == ov.Type.f32 else "tensor(int64)")
            for name, port in zip(names, compiled.inputs, strict=True)
        ]

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        # GigaAM queries input and output metadata when resolving float types.
        return [SimpleNamespace(name=f"output_{i}", type="tensor(float)"
                                if p.element_type == ov.Type.f32 else "tensor(int64)")
                for i, p in enumerate(self.compiled.outputs)]

    def run(self, output_names, feed):
        values = [feed[node.name] for node in self.inputs]
        if self.ctc:
            # The last packet can have fewer valid encoder frames.
            length = values[0].shape[-1]
            padding = self.inputs[0].shape[-1] - length
            values[0] = np.pad(values[0], ((0, 0), (0, 0), (0, padding)))
        outputs = list(self.compiled(values).values())
        if self.ctc:
            outputs[0] = outputs[0][:, :length]
        return outputs


@torch.inference_mode()
def stream_graphs(model, variant, context):
    implementation = sys.modules[type(model).__module__]
    encoder = model.encoder
    chunk = int(context / encoder.frame_shift_ms)
    left = next(c.left_context for c in model.cfg.streaming.contexts if c.future_context_ms == context)
    factor = encoder.subsampling_factor
    # Use the official streaming export functions, including all frontend and layer caches.
    state = encoder.create_stream_state(chunk, left)
    warm = torch.zeros(1, model.cfg.preprocessor.features, factor * (left + chunk))
    encoder(warm, torch.tensor([warm.shape[-1]]), state=state, final=True)
    front = [torch.zeros_like(t) for t in state.frontend]
    caches = [torch.zeros_like(t) for t in state.tensors()]
    encoder._onnx_context = (chunk, left, False)
    encoder._onnx_caches = caches
    graphs = {}

    def session(name, module, inputs, names, ctc=False):
        graphs[name] = (module, tuple(inputs), names, ctc)
        return name

    session("frontend", ExportMethod(encoder, "forward_frontend_for_export"),
            (warm[:, :, :factor * chunk], torch.tensor([factor * chunk]), *front),
            ["features", "lengths", *[f"front_{i}" for i in range(len(front))]])
    session("step", ExportMethod(model, "forward_for_export"),
            encoder.input_example(), encoder.input_names())
    heads = {}
    for name, head in model.heads.items():
        if variant == "rnnt":
            heads[name] = [
                session(f"{name}_{part}", module, module.input_example(batch_size=1), module.input_names())
                for part, module in (("predict", head.decoder), ("joint", head.joint))
            ]
        else:
            heads[name] = [session(name, head, (torch.zeros(1, encoder.feat_out, chunk),),
                                   head.input_names(), ctc=True)]
    manifest = dict(future_context_ms=context, subsampling_factor=factor,
                    frame_shift_ms=encoder.frame_shift_ms, encoder_dim=encoder.feat_out,
                    frontend={"states": implementation._state_schema(front)},
                    states=implementation._state_schema(caches))
    return graphs, manifest, heads


@torch.inference_mode()
def create_stream(variant, context):
    model = load_checkpoint(variant)
    implementation = sys.modules[type(model).__module__]
    graphs, manifest, names = stream_graphs(model, variant, context)
    core = ov.Core()
    directory = ROOT / "ir" / variant / f"stream_{context}ms"
    compiled = {
        name: GPUSession(compile_gpu(core, directory / f"{name}.xml", module, inputs), ports, ctc=ctc)
        for name, (module, inputs, ports, ctc) in graphs.items()
    }
    frontend, step = compiled["frontend"], compiled["step"]
    heads = {head: [compiled[key] for key in keys] for head, keys in names.items()}
    sessions = dict(frontend=frontend, encoder=step, heads=heads, manifest=manifest)
    stream = implementation.GigaAMModel.create_onnx_stream(model.cfg, sessions, context)
    return stream, core.get_property("GPU", "FULL_DEVICE_NAME")


@contextmanager
def file_packets(path, size):
    if not path.is_file():
        raise FileNotFoundError(path)
    with subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                           "-map", "0:a:0", "-ar", str(RATE), "-ac", "1",
                           "-f", "f32le", "pipe:1"], stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)) as proc:
        def read():
            while data := proc.stdout.read(size * 4):
                yield np.frombuffer(data, dtype="<f4").copy()
            if proc.wait():
                raise RuntimeError(f"FFmpeg could not decode {path}")
        try:
            yield read()
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()


@contextmanager
def microphone_packets(device, size, stop):
    packets = Queue(maxsize=1 + 20 * RATE // size)
    errors = []

    def capture(data, frames, timing, status):
        if status.input_overflow:
            errors.append("Microphone input overflow")
            raise sd.CallbackAbort
        try:
            packets.put_nowait(data[:, 0].copy())
        except Full:
            errors.append("Recognition is more than 20 seconds behind the microphone")
            raise sd.CallbackAbort

    with sd.InputStream(device=device, channels=1, samplerate=RATE, dtype="float32",
                        blocksize=size, callback=capture, latency="high") as mic:
        def read():
            while not stop.is_set() and (mic.active or not packets.empty()):
                try:
                    packet = packets.get(timeout=0.5)
                except Empty:
                    continue
                yield packet
            if errors:
                raise RuntimeError(errors[0])
        yield read()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", nargs="?", choices=["rnnt", "ctc"], default="rnnt")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("-i", "--input", help="Audio path, or 'mic' for the microphone")
    inputs.add_argument("--mic", action="store_true", help="Use the microphone")
    parser.add_argument("--mic-device", type=int, help="Input device index from --list-mics")
    parser.add_argument("--list-mics", action="store_true")
    parser.add_argument("--context", type=int, choices=[160, 320, 640], default=160)
    parser.add_argument("-o", "--output", type=Path, help="Optional output JSON file")
    args = parser.parse_args()
    if args.list_mics:
        devices = [(i, d) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"]]
        for i, d in devices:
            host = sd.query_hostapis(d["hostapi"])["name"]
            print(f"{i}: {d['name']} ({host})")
        if not devices:
            print("No microphone input devices found.")
        return
    microphone = args.mic or args.input == "mic"
    if args.mic_device is not None and not microphone:
        parser.error("--mic-device requires --mic or -i mic")
    packet_size = RATE * args.context // 1000
    stop = Event()
    if microphone:
        sd.check_input_settings(device=args.mic_device, channels=1, samplerate=RATE, dtype="float32")
        packets = microphone_packets(args.mic_device, packet_size, stop)
        source = sd.query_devices(args.mic_device, "input")["name"]
    else:
        path = Path(args.input) if args.input else DATA / "middle.wav"
        packets = file_packets(path, packet_size)
        source = str(path)

    torch.set_num_threads(4)
    stream, device = create_stream(args.variant, args.context)
    print(f"{device} | {source} | {args.context} ms", file=sys.stderr, flush=True)
    if microphone:
        print("Listening. Press Ctrl+C to finish and save.", file=sys.stderr, flush=True)
    parts = {"raw": [], "e2e": []}
    samples = 0

    def publish(result):
        for name in parts:
            parts[name].append(result[name].text)
        print(result["e2e"].text, end="", flush=True)

    previous = signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        with packets as audio:
            for packet in audio:
                publish(stream.transcribe_partial(torch.from_numpy(packet)))
                samples += len(packet)
                if stop.is_set():
                    break
        publish(stream.flush())
    finally:
        signal.signal(signal.SIGINT, previous)
    print()
    if args.output:
        result = dict(variant=args.variant, device=device, input=source, seconds=samples / RATE,
                      future_context_ms=args.context, **{k: "".join(v) for k, v in parts.items()})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
