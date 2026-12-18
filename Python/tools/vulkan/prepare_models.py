"""Export the local GigaAM checkpoints for native ONNX Runtime / Vulkan inference."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT.parent / "Rust" / "backends" / "vulkan"
sys.path.insert(0, str(ROOT))
from example import AcousticGraph, load_checkpoint
from streaming import stream_graphs


def export(path, module, inputs):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Exporting {path}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / path.name
        torch.onnx.export(module.eval(), tuple(inputs), str(target), opset_version=17,
                          dynamo=False, input_names=[f"input_{i}" for i in range(len(inputs))])
        target.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=["ctc", "rnnt", "ssl"],
                        choices=["ctc", "rnnt", "ssl"])
    parser.add_argument("--destination", type=Path, default=BACKEND / "models")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for variant in args.variants:
        target = args.destination / variant
        target.mkdir(parents=True, exist_ok=True)
        source = ROOT / "models" / variant
        revision = target / "revision.txt"
        if revision.exists() and revision.read_bytes() != (source / "revision.txt").read_bytes():
            raise ValueError(f"Different model revision in {target}. Use a fresh destination.")
        for path in [source / "config.json", source / "LICENSE", source / "revision.txt",
                     *source.glob("*tokenizer.model")]:
            shutil.copy2(path, target / path.name)
        model = load_checkpoint(variant)
        for context in ([0] if variant == "ssl" else [0, 160, 320, 640]):
            for width in [799, 2999]:
                export(target / f"encoder_{width}_{context}.onnx", AcousticGraph(model, context),
                       [torch.zeros(1, 64, width), torch.tensor([width])])
            if context:
                graphs, _, _ = stream_graphs(model, variant, context)
                for name, (module, inputs, _, _) in graphs.items():
                    export(target / f"stream_{context}ms" / f"{name}.onnx", module, inputs)
        if variant == "rnnt":
            for name, head in model.heads.items():
                for suffix, module in [("predict", head.decoder), ("joint", head.joint)]:
                    export(target / f"{name}_{suffix}.onnx", module, module.input_example(batch_size=1))


if __name__ == "__main__":
    main()
