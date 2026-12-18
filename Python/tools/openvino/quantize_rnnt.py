"""Calibrate the installed OpenVINO RNN-T encoder and publish a separate INT8 pack."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import openvino as ov
from openvino import opset13 as ops

MODELS = Path(__file__).resolve().parents[3] / "Rust/backends/openvino/models"
CPU = {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY"}


def features(audio, seconds):
    """Match speech-acoustic: 20 ms periodic Hann, 10 ms hop, 64 HTK log-mel bands."""
    data = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-t", str(seconds),
        "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "pipe:1",
    ])
    pcm = np.frombuffer(data, dtype="<f4")
    if len(pcm) < 16000 * 30:
        raise ValueError("Provide at least 30 seconds of representative speech")
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 320)[::160]
    power = np.abs(np.fft.rfft(frames * np.hanning(321)[:-1], axis=1)) ** 2
    edges = 700 * (np.geomspace(1, 1 + 8000 / 700, 66) - 1)
    hz = np.arange(161) * 50
    filters = np.stack([np.maximum(0, np.minimum((hz-a)/(b-a), (c-hz)/(c-b)))
                        for a, b, c in zip(edges, edges[1:], edges[2:])])
    mel = np.log(np.clip(filters @ power.T, 1e-9, 1e9)).astype(np.float32)
    if not np.isfinite(mel).all() or np.ptp(mel) < 1:
        raise ValueError("Invalid or silent calibration recording")
    return mel


def linear_layers(model):
    for node in model.get_ordered_ops():
        if node.get_type_name() != "MatMul" or not node.get_attributes()["transpose_b"]:
            continue
        weight = node.input_value(1).get_node()
        if weight.get_type_name() == "Convert":
            weight = weight.input_value(0).get_node()
        if weight.get_type_name() == "Constant" and len(weight.shape) == 2:
            yield node, weight


def infer(compiled, inputs):
    return list(compiled(inputs).values())


def samples(core, path, model, mel):
    if path.stem != "step":
        width = model.input(0).shape[-1]
        for start in range(0, mel.shape[1] - width + 1, width + 1):
            yield [mel[None, :, start:start+width].copy(), np.array([width], dtype=np.int64)]
        return
    front = core.compile_model(str(path.with_name("frontend.xml")), "CPU", CPU)
    width = front.input(0).shape[-1]
    front_state = [np.zeros(p.shape, p.element_type.to_dtype()) for p in front.inputs[2:]]
    step_state = [np.zeros(p.shape, p.element_type.to_dtype()) for p in model.inputs[2:]]
    for start in range(0, mel.shape[1] - width + 1, width):
        block = mel[None, :, start:start+width].copy()
        x, length, *front_state = infer(front, [block, np.array([width], np.int64), *front_state])
        outputs = yield [x, length, *step_state]
        step_state = outputs[2:len(model.inputs)]


def calibrate(core, path, model, mel, layers):
    # Attach scalar observers to a clone so none are retained in the exported graph.
    probe = model.clone()
    observers = []
    for layer, _ in linear_layers(probe):
        value = layer.input_value(0)
        axes = np.arange(len(value.shape), dtype=np.int64)
        observers.append(ops.reduce_max(ops.absolute(value), axes).output(0))
    probe.add_outputs(observers)
    compiled = core.compile_model(probe, "CPU", CPU)
    ranges = np.zeros(len(layers), np.float32)
    source = samples(core, path, model, mel)
    inputs = next(source)
    while True:
        outputs = infer(compiled, inputs)
        maxima = np.asarray(outputs[len(model.outputs):], dtype=np.float32).reshape(-1)
        ranges = np.maximum(ranges, maxima)
        try:
            inputs = source.send(outputs)
        except StopIteration:
            break
    if not np.isfinite(ranges).all() or np.any(ranges <= 0):
        raise ValueError(f"Invalid calibration ranges in {path}")
    return ranges


def convert(core, source, dest, mel):
    model = core.read_model(source)
    layers = list(linear_layers(model))
    if not layers:
        raise ValueError(f"No linear layers found in {source}")
    ranges = calibrate(core, source, model, mel, layers)
    for (layer, weight), limit in zip(layers, ranges, strict=True):
        weights = weight.data.astype(np.float32)
        scale = np.maximum(np.max(np.abs(weights), axis=1, keepdims=True) / 127, 1e-12)
        codes = np.rint(weights / scale).clip(-127, 127).astype(np.int8)
        restored = ops.multiply(ops.convert(ops.constant(codes), "f32"), ops.constant(scale))
        low, high = ops.constant(-limit), ops.constant(limit)
        activation = ops.fake_quantize(layer.input_value(0), low, high, low, high, 255)
        layer.input(0).replace_source_output(activation.output(0))
        layer.input(1).replace_source_output(restored.output(0))
    model.validate_nodes_and_infer_types()
    ov.serialize(model, dest)
    saved = core.read_model(dest)
    for before, after in [(model.inputs, saved.inputs), (model.outputs, saved.outputs)]:
        if [(p.shape, p.element_type) for p in before] != [(p.shape, p.element_type) for p in after]:
            raise ValueError(f"Changed port signature in {dest}")
    compiled = core.compile_model(saved, "CPU", CPU)
    count = 0
    for op in compiled.get_runtime_model().get_ops():
        info = op.get_rt_info()
        if info["layerType"].value in ("FullyConnected", "MatMul") and info["runtimePrecision"].value in ("i8", "u8"):
            count += 1
    print(f"{source.name} ({source.parent.name}): {len(layers)} quantized, {count} CPU INT8 operations", flush=True)
    if not count:
        raise RuntimeError("OpenVINO CPU did not select INT8 kernels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=90)
    parser.add_argument("--models", type=Path, default=MODELS)
    args = parser.parse_args()
    source = args.models / "rnnt"
    target = args.models / "rnnt-int8"
    if target.exists():
        raise FileExistsError(target)
    graphs = [source / f"encoder_{width}_{context}.xml"
              for width in (2999, 799) for context in (0, 160, 320, 640)]
    streams = [source / f"stream_{ms}ms" for ms in (160, 320, 640)]
    graphs.extend(folder / "step.xml" for folder in streams)
    resources = ["config.json", "LICENSE", "revision.txt", "e2e_tokenizer.model", "raw_tokenizer.model"]
    heads = [folder / f"{head}_{part}.xml" for folder in [source, *streams]
             for head in ("raw", "e2e") for part in ("joint", "predict")]
    required = graphs + heads + [folder / "frontend.xml" for folder in streams]
    for path in required + [p.with_suffix(".bin") for p in required] + [source / name for name in resources]:
        if not path.is_file():
            raise FileNotFoundError(path)
    mel = features(args.audio, args.seconds)
    core = ov.Core()
    with tempfile.TemporaryDirectory(dir=args.models) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        for name in resources:
            shutil.copy2(source / name, stage / name)
        for graph in heads + [folder / "frontend.xml" for folder in streams]:
            for path in (graph, graph.with_suffix(".bin")):
                dest = stage / path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
        for graph in graphs:
            convert(core, graph, stage / graph.relative_to(source), mel)
        stage.rename(target)
    print(target)


if __name__ == "__main__":
    main()
