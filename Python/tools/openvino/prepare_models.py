"""Install existing GigaAM IR and decoder resources. Only used during packaging."""
import argparse
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT.parent / "Rust" / "backends" / "openvino"

def install(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if os.path.samefile(source, destination):
            return
        if source.stat().st_size == destination.stat().st_size:
            import filecmp
            if filecmp.cmp(source, destination, shallow=False):
                return
        raise FileExistsError(f"Different file already installed: {destination}")
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--destination", type=Path, default=BACKEND / "models")
    args = parser.parse_args()
    for variant in ("ctc", "rnnt", "ssl"):
        target = args.destination / variant
        checkpoint = args.root / "models" / variant
        ir = args.root / "ir" / variant
        for name in ["config.json", "LICENSE", "revision.txt"]:
            install(checkpoint / name, target / name)
        for src in checkpoint.glob("*tokenizer.model"):
            install(src, target / src.name)
        graphs = sorted(ir.rglob("*.xml"))
        if not graphs:
            raise ValueError(f"No IR graphs in {ir}")
        for xml in graphs:
            for src in [xml.with_suffix(".bin"), xml]:
                install(src, target / src.relative_to(ir))

if __name__ == "__main__":
    main()
