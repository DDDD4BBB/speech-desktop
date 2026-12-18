"""Run an official GigaAM-v4 checkpoint on an Intel GPU using OpenVINO."""

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import openvino as ov
import soundfile as sf
import torch
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data"
RATE = 16000
CHUNK = 30 * RATE


def load_checkpoint(variant):
    directory = ROOT / "models" / variant
    name = f"gigaam_{variant}"
    spec = importlib.util.spec_from_file_location(name, directory / "modeling_gigaam.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    config = module.GigaAMConfig.from_json_file(directory / "config.json")
    config._tokenizer_paths = {
        path.name: str(path) for path in directory.glob("*tokenizer.model")
    }
    network = module.GigaAMModel(config)
    network.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    return network.eval().model


class AcousticGraph(torch.nn.Module):
    def __init__(self, model, context):
        super().__init__()
        self.model = model
        self.context = context

    def forward(self, features, lengths):
        options = {}
        embedding = self.model.encode_language(None, features.shape[0])
        if embedding is not None:
            options["lang_embedding"] = embedding
        if self.context:
            options["chunk_size"] = int(self.context / self.model.encoder.frame_shift_ms)
            options["left_context"] = next(
                c.left_context for c in self.model.cfg.streaming.contexts
                if c.future_context_ms == self.context
            )
        encoded, lengths = self.model.encoder(features, lengths, **options)
        if self.model.language_fusion is not None:
            encoded = self.model.language_fusion(encoded, embedding)
        if self.model.cfg.model_name == "ctc":
            return lengths, *(head(encoded).argmax(-1) for head in self.model.heads.values())
        return lengths, encoded


def compile_gpu(core, path, module, inputs):
    if not path.exists():
        print(f"Exporting {path.name}", flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        traced = torch.jit.trace(module.eval(), inputs, check_trace=False)
        graph = ov.convert_model(traced, input=[tuple(x.shape) for x in inputs])
        ov.save_model(graph, path)
    compiled = core.compile_model(path, "GPU", {"INFERENCE_PRECISION_HINT": "f32"})
    devices = compiled.get_property("EXECUTION_DEVICES")
    if not devices or any(not d.startswith("GPU") for d in devices):
        raise RuntimeError(f"Unexpected execution devices: {devices}")
    return compiled


def compile_rnnt_head(core, directory, name, head):
    inputs = head.decoder.input_example(batch_size=1)
    predict = compile_gpu(core, directory / f"{name}_predict.xml", head.decoder, inputs)
    joint = compile_gpu(core, directory / f"{name}_joint.xml", head.joint,
                        head.joint.input_example(batch_size=1))
    return predict, joint, inputs[1:]


def rnnt_text(predict, joint, initial_state, decoding, frames):
    h, c = (x.numpy() for x in initial_state)
    label = np.array([[decoding.blank_id]], dtype=np.int64)
    tokens = []
    prediction, h, c = predict([label, h, c]).values()
    for frame in frames.T:
        encoder_input = np.ascontiguousarray(frame[None, :, None])
        for _ in range(decoding.max_symbols):
            scores = joint([encoder_input, prediction.transpose(0, 2, 1)])[0]
            token = int(scores.argmax())
            if token == decoding.blank_id:
                break
            tokens.append(token)
            label[0, 0] = token
            prediction, h, c = predict([label, h, c]).values()
    return decoding.tokenizer.decode(tokens)


@contextmanager
def open_audio(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        source = sf.SoundFile(path)
    except sf.LibsndfileError:
        source = None
    if source is not None:
        with source:
            if source.samplerate == RATE and source.channels == 1:
                yield source
                return
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "mono.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                        "-map", "0:a:0", "-ac", "1", "-ar", str(RATE),
                        "-c:a", "pcm_f32le", "-rf64", "auto", str(wav)], check=True)
        with sf.SoundFile(wav) as source:
            yield source


def audio_chunks(source):
    while source.tell() < len(source):
        start = source.tell()
        audio = source.read(CHUNK, dtype="float32")
        if source.tell() < len(source):
            # Cut at the quietest 40 ms in the last five seconds.
            window = 640
            offset = 25 * RATE
            windows = audio[offset:].reshape(-1, window)
            quietest = np.mean(windows ** 2, axis=1).argmin()
            cut = offset + int(quietest) * window + window // 2
            audio = audio[:cut]
            source.seek(start + cut)
        yield start, audio


def infer_chunk(args, model, heads, compiled, wav, samples, features, lengths):
    result = list(compiled([features.numpy(), lengths.numpy()]).values())
    count = int(result[0].item())
    output = {"frames": count}
    if args.variant == "ssl":
        embedding = result[1][0, :, :count]
        if not np.isfinite(embedding).all():
            raise ValueError("Non-finite SSL features")
        output["embedding"] = embedding
        output["shape"] = list(embedding.shape)
    elif args.variant == "ctc":
        for (name, decoding), labels in zip(model.decodings.items(), result[1:]):
            output[name] = decoding.decode_labels(torch.from_numpy(labels),
                                                  torch.tensor([count]))[0][0]
    else:
        for name, head in heads.items():
            output[name] = rnnt_text(*head, model.decodings[name],
                                     result[1][0, :, :count])
    if args.verify:
        expected, size = model(wav, samples, future_context_ms=args.context or None)
        assert count == int(size.item())
        if args.variant == "ssl":
            reference = expected[0, :, :count].numpy().ravel()
            actual = embedding.ravel()
            output["reference_cosine"] = float(np.dot(actual, reference) /
                                               (np.linalg.norm(actual) * np.linalg.norm(reference)))
        else:
            reference = model.decode(expected, size)
            output["reference_match"] = {name: text[0] == output[name]
                                         for name, text in reference.items()}
    return output


@torch.inference_mode()
def run(args):
    report = args.output
    if report.is_dir() or report.suffix.lower() != ".json":
        suffix = f"_{args.context}ms" if args.context else ""
        report = report / f"{args.variant}{suffix}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    core = ov.Core()
    device = core.get_property("GPU", "FULL_DEVICE_NAME")
    print(device, flush=True)
    model = load_checkpoint(args.variant)
    directory = ROOT / "ir" / args.variant
    heads = {}
    if args.variant == "rnnt":
        heads = {name: compile_rnnt_head(core, directory, name, head)
                 for name, head in model.heads.items()}
    compiled = None
    segments = []
    embeddings = []
    with open_audio(args.audio) as source:
        total = len(source)
        if total < 320:
            raise ValueError("Audio must be at least 20 ms long")
        for start, audio in audio_chunks(source):
            size = len(audio)
            if total > CHUNK:
                audio = np.pad(audio, (0, CHUNK - size))
            wav = torch.from_numpy(audio)[None]
            samples = torch.tensor([size])
            features, lengths = model.preprocessor(wav, samples)
            if compiled is None:
                path = directory / f"encoder_{features.shape[-1]}_{args.context}.xml"
                compiled = compile_gpu(core, path, AcousticGraph(model, args.context),
                                       (features, lengths))
            segment = infer_chunk(args, model, heads, compiled, wav, samples, features, lengths)
            if args.variant == "ssl":
                embeddings.append(segment.pop("embedding"))
            segment.update(start=start / RATE, end=(start + size) / RATE)
            segments.append(segment)
            if total > CHUNK:
                print(f"{segment['end']:.1f} / {total / RATE:.1f} s", flush=True)

    output = {"variant": args.variant, "device": device,
              "execution_devices": compiled.get_property("EXECUTION_DEVICES"),
              "audio": str(args.audio), "seconds": total / RATE,
              "future_context_ms": args.context or None,
              "frames": sum(s["frames"] for s in segments)}
    if args.variant == "ssl":
        embedding = np.concatenate(embeddings, axis=1)
        np.save(report.with_suffix(".npy"), embedding)
        output["shape"] = list(embedding.shape)
        if args.verify:
            output["reference_cosine"] = min(s["reference_cosine"] for s in segments)
    else:
        for key in ("raw", "e2e"):
            output[key] = " ".join(s[key].strip() for s in segments if s[key].strip())
        if args.verify:
            output["reference_match"] = {k: all(s["reference_match"][k] for s in segments)
                                         for k in ("raw", "e2e")}
    if len(segments) > 1:
        output["segments"] = segments
    serialized = json.dumps(output, ensure_ascii=False, indent=2)
    report.write_text(serialized, encoding="utf-8")
    print(serialized if len(segments) == 1 else f"Saved {report}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["ctc", "rnnt", "ssl"])
    parser.add_argument("-i", "--input", "--audio", dest="audio", type=Path,
                        default=DATA / "middle.wav", help="Input audio (default: middle.wav)")
    parser.add_argument("-o", "--output", type=Path, default=DATA / "results",
                        help="Output .json file or directory (default: results)")
    parser.add_argument("--context", type=int, choices=[0, 160, 320, 640], default=0,
                        help="ASR future context in ms, evaluated on the entire clip")
    parser.add_argument("--verify", action="store_true", help="Also compare with CPU PyTorch")
    args = parser.parse_args()
    if args.variant == "ssl" and args.context:
        parser.error("--context applies to ASR variants")
    torch.set_num_threads(4)
    run(args)
