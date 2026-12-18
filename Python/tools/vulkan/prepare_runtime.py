"""Prepare the pinned ONNX host, Dawn plugin and local Vulkan loader."""
import argparse
import os
from pathlib import Path
import runpy
import shutil

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT.parent / "Rust" / "backends" / "vulkan"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Directory with the original .nupkg archives")
    dest = BACKEND / "runtime"
    install = runpy.run_path(str(ROOT / "tools" / "onnx" / "prepare_runtime.py"))["install"]
    install(dest, parser.parse_args().cache, webgpu=True)
    if os.name == "nt":
        # Dawn loads vulkan-1.dll from the plugin directory on Windows.
        shutil.copyfile(Path(os.environ["SystemRoot"]) / "System32" / "vulkan-1.dll",
                        dest / "vulkan-1.dll")
