"""Export static OpenVINO profiles or complete Speech Desktop packages."""
import argparse
from pathlib import Path
import sys
import tempfile

from prepare_models import ROOT
sys.path.insert(0, str(ROOT))
import openvino as ov
import torch
from example import AcousticGraph, load_checkpoint


def export(target, module, inputs):
    if target.is_file() and target.with_suffix(".bin").is_file():
        return
    print(target, flush=True)
    traced = torch.jit.trace(module.eval(), inputs, check_trace=False)
    graph = ov.convert_model(traced, input=[tuple(tensor.shape) for tensor in inputs])
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        xml = Path(tmp) / target.name
        ov.save_model(graph, xml)
        xml.with_suffix(".bin").replace(target.with_suffix(".bin"))
        xml.replace(target)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true",
                        help="Also export 8-second profiles, decoders and streaming graphs")
    parser.add_argument("--variants", nargs="+", choices=("ctc", "rnnt", "ssl"),
                        default=("ctc", "rnnt", "ssl"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    for variant in args.variants:
        directory = ROOT / "ir" / variant
        contexts = (160, 320, 640) if variant != "ssl" else ()
        model = None
        for frames in ((799, 2999) if args.complete else (2999,)):
            for context in (0, *contexts):
                target = directory / f"encoder_{frames}_{context}.xml"
                if target.is_file() and target.with_suffix(".bin").is_file():
                    continue
                if model is None:
                    model = load_checkpoint(variant)
                inputs = (torch.zeros(1, 64, frames), torch.tensor([frames]))
                export(target, AcousticGraph(model, context), inputs)

        if not args.complete or variant == "ssl":
            continue
        from streaming import stream_graphs

        if model is None:
            model = load_checkpoint(variant)
        if variant == "rnnt":
            for name, head in model.heads.items():
                for part, module in (("predict", head.decoder), ("joint", head.joint)):
                    export(directory / f"{name}_{part}.xml", module,
                           module.input_example(batch_size=1))
        for context in contexts:
            graphs, _, _ = stream_graphs(model, variant, context)
            for name, (module, inputs, _, _) in graphs.items():
                export(directory / f"stream_{context}ms" / f"{name}.xml", module, inputs)

if __name__ == "__main__":
    main()
