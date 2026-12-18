"""Benchmark the project ASR paths sequentially on middle.wav (no audio or JSON I/O in timings)."""
import gc
import json
import statistics
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import openvino as ov
import soundfile as sf
import torch

import example as ex
from streaming import create_stream


def batch_runner(variant, context, wav):
    core = ov.Core()
    model = ex.load_checkpoint(variant)
    directory = ex.ROOT / "ir" / variant
    heads = {}
    if variant == "rnnt":
        heads = {n: ex.compile_rnnt_head(core, directory, n, h) for n, h in model.heads.items()}
    samples = torch.tensor([wav.numel()])
    wav = wav[None]
    example = model.preprocessor(wav, samples)
    compiled = ex.compile_gpu(core, directory / f"encoder_{example[0].shape[-1]}_{context}.xml",
                              ex.AcousticGraph(model, context), example)
    args = SimpleNamespace(variant=variant, verify=False)

    def run():
        features, lengths = model.preprocessor(wav, samples)
        result = ex.infer_chunk(args, model, heads, compiled, wav, samples, features, lengths)
        assert result["frames"] > 0
        if variant != "ssl":
            assert result["e2e"] and result["raw"]
        return [], None
    return run


def stream_runner(variant, context, wav):
    stream, _ = create_stream(variant, context)
    packets = wav.split(context * ex.RATE // 1000)

    def run():
        stream.reset_state()
        calls = []
        arrival = available = 0.0
        first = None
        for packet in packets:
            arrival += packet.numel() / ex.RATE
            start = perf_counter()
            piece = stream.transcribe_partial(packet)["e2e"].text
            elapsed = perf_counter() - start
            calls.append(elapsed)
            available = max(arrival, available) + elapsed
            if first is None and piece.strip():
                first = available
        tail = stream.flush()["e2e"].text
        assert first is not None or tail
        return calls, first
    return run


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    audio, rate = sf.read(ex.DATA / "middle.wav", dtype="float32")
    assert rate == ex.RATE and audio.ndim == 1
    wav = torch.from_numpy(audio)
    seconds = len(audio) / rate
    report = dict(audio="middle.wav", seconds=seconds, warmups=1, repeats=5,
                  device=ov.Core().get_property("GPU", "FULL_DEVICE_NAME"),
                  openvino=ov.__version__, rows=[])
    cases = [("batch", v, c) for c in (0, 160, 320, 640) for v in ("ctc", "rnnt")]
    cases += [("batch", "ssl", 0)]
    cases += [("stream", v, c) for c in (160, 320, 640) for v in ("ctc", "rnnt")]
    for mode, variant, context in cases:
        print(mode, variant, context, flush=True)
        folder = ex.ROOT / "ir" / variant
        has_ir = (folder / f"stream_{context}ms" / "step.xml").exists() if mode == "stream" else True
        factory = stream_runner if mode == "stream" else batch_runner
        start = perf_counter()
        run = factory(variant, context, wav)
        setup = perf_counter() - start
        if not has_ir:
            del run
            gc.collect()
            start = perf_counter()
            run = factory(variant, context, wav)
            setup = perf_counter() - start
        run()
        times, calls, firsts = [], [], []
        for _ in range(report["repeats"]):
            start = perf_counter()
            packets, first = run()
            times.append(perf_counter() - start)
            calls.extend(packets)
            if first is not None:
                firsts.append(first)
        median = statistics.median(times)
        row = dict(mode=mode, variant=variant, context_ms=context, setup_s=setup,
                   times_s=times, median_s=median, realtime_x=seconds / median)
        if calls:
            row.update(packet_p95_ms=float(np.percentile(calls, 95))*1000,
                       simulated_first_text_s=statistics.median(firsts))
        report["rows"].append(row)
        (ex.DATA / "results" / "performance.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(row, flush=True)
        del run
        gc.collect()


if __name__ == "__main__":
    main()
