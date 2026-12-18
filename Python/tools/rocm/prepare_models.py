"""Install ONNX models for the native MIGraphX backend."""
import argparse
import os
from pathlib import Path
import runpy
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT.parent / "Rust" / "backends" / "rocm"


def install(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for variant in ("ctc", "rnnt", "ssl"):
        model = source / variant
        if not (model / "config.json").is_file():
            continue
        target = destination / variant
        revision = model / "revision.txt"
        target_revision = target / revision.name
        if target_revision.exists() and target_revision.read_bytes() != revision.read_bytes():
            raise ValueError(f"Different model revision in {target}")
        # Install revision first for retry, expose config only after the graphs.
        paths = [p for p in model.rglob("*") if p.name not in (
            "revision.txt", "config.json", "step_packed.onnx"
        )]
        for path in [revision, *paths, model / "config.json"]:
            if not path.is_file():
                continue
            if path.name == "config.json":
                export_native_batch(model, target, variant)
            output = target / path.relative_to(model)
            if output.is_file():
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
                stage = Path(tmp) / "file"
                try:
                    os.link(path, stage)
                except OSError:
                    shutil.copy2(path, stage)
                stage.replace(output)
    if not any(destination.glob("*/config.json")):
        raise FileNotFoundError(f"No exported ONNX models in {source}")


def export_native_batch(source, target, variant):
    pending = []
    for path in source.glob("encoder_*.onnx"):
        parts = path.stem.split("_")
        if len(parts) != 3 or not all(p.isdecimal() for p in parts[1:]):
            continue
        width, context = map(int, parts[1:])
        output = target / path.with_suffix(".native.onnx").name
        if context and not output.is_file():
            pending.append((output, width, context))
    if not pending:
        return

    import torch

    exporter = runpy.run_path(str(ROOT / "tools" / "vulkan" / "prepare_models.py"))

    if (ROOT / "models" / variant / "revision.txt").read_bytes() != (
        source / "revision.txt"
    ).read_bytes():
        raise ValueError(f"Local {variant} checkpoint does not match the source export")

    torch.set_num_threads(4)
    with torch.inference_mode():
        model = exporter["load_checkpoint"](variant)
        for output, width, context in sorted(pending):
            exporter["export"](
                output, exporter["AcousticGraph"](model, context),
                [torch.zeros(1, 64, width), torch.tensor([width])],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BACKEND.parent / "vulkan" / "models")
    install(parser.parse_args().source, BACKEND / "models")
