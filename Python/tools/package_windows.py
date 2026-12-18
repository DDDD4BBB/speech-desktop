"""Package a Windows x64 release asset from built binaries and prepared models."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "Rust"
REQUIRED_RUNTIME = {
    "openvino": (
        "openvino_c.dll", "openvino.dll", "openvino_ir_frontend.dll",
        "openvino_intel_cpu_plugin.dll", "openvino_intel_gpu_plugin.dll", "tbb12.dll",
    ),
    "vulkan": (
        "onnxruntime.dll", "onnxruntime_providers_shared.dll",
        "onnxruntime_providers_webgpu.dll", "vulkan-1.dll",
    ),
    "rocm": (
        "gfx1103/bin/migraphx_c.dll", "gfx1103/bin/migraphx_gpu.dll",
        "gfx1103/bin/amdhip64_7.dll", "gfx1103/bin/rocblas.dll",
        "gfx1103/bin/rocblas/library/TensileLibrary_lazy_gfx1103.dat",
        "gfx1103/.kpack/blas_lib_gfx1103.kpack",
    ),
    "cuda": (
        "speech_cuda_adapter.dll", "speech-cuda-prepare.exe",
        "nvinfer_10.dll", "nvinfer_builder_resource_10.dll", "nvonnxparser_10.dll",
        "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "nvrtc64_120_0.dll",
    ),
}


def stage_file(source, dest):
    if not source.is_file():
        raise FileNotFoundError(source)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)


def stage_tree(source, dest):
    if not source.is_dir():
        raise FileNotFoundError(source)
    for path in source.rglob("*"):
        if path.is_file():
            stage_file(path, dest / path.relative_to(source))


def stage_backend(args, stage):
    name = args.asset
    source = args.source or RUST / "backends" / name
    runtime = args.runtime or source / "runtime"
    dest = stage / "backends" / name
    for dll in REQUIRED_RUNTIME[name]:
        if not (runtime / dll).is_file():
            raise FileNotFoundError(runtime / dll)
    if name == "openvino":
        for pattern in ("*.dll", "*.xml"):
            for path in runtime.glob(pattern):
                stage_file(path, dest / "runtime" / path.name)
    elif name == "rocm":
        stage_tree(runtime / "gfx1103", dest / "runtime" / "gfx1103")
    elif name == "cuda":
        if not any(runtime.glob("nvrtc-builtins64_*.dll")):
            raise FileNotFoundError(f"No NVRTC builtins DLL in {runtime}")
        for path in runtime.glob("*.dll"):
            stage_file(path, dest / "runtime" / path.name)
        stage_file(runtime / "speech-cuda-prepare.exe", dest / "runtime/speech-cuda-prepare.exe")
        stage_file(ROOT / "Python/tools/cuda/prepare_models.py",
                   stage / "Python/tools/cuda/prepare_models.py")
        if not args.python or not all((args.python / name).is_file()
                                      for name in ("python.exe", "python312.dll", "python312.zip")):
            raise ValueError("Provide the extracted x64 embeddable Python with --python")
        stage_tree(args.python, dest / "python")
    else:
        stage_tree(runtime, dest / "runtime")
    models = "onnx" if name == "cuda" else "models"
    if not any((source / models).glob("*/config.json")):
        raise FileNotFoundError(f"No prepared models in {source / models}")
    stage_tree(source / models, dest / models)
    for notice in args.notice:
        stage_file(notice, dest / "licenses" / notice.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=("app", *REQUIRED_RUNTIME))
    parser.add_argument("version", help="Release tag, e.g. v0.1.2")
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Override the model or executable directory")
    parser.add_argument("--runtime", type=Path, help="Override the prepared runtime directory")
    parser.add_argument("--python", type=Path, help="Extracted x64 embeddable Python for CUDA")
    parser.add_argument("--msvc", type=Path, help="Visual Studio x64 redistributable CRT directory")
    parser.add_argument("--notice", action="append", type=Path, default=[],
                        help="Include a vendor license or notice (repeatable)")
    parser.add_argument("--seven-zip", default="7z")
    args = parser.parse_args()
    if not args.version or not all(c.isascii() and (c.isalnum() or c in ".-")
                                   for c in args.version):
        parser.error("version must be a release tag")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        work = Path(tmp)
        stage = work / "package"
        stage.mkdir()
        if args.asset == "app":
            source = args.source or RUST / "target/release"
            for exe in ("speech-desktop.exe", "speech-cli.exe"):
                stage_file(source / exe, stage / exe)
            if args.msvc:
                for dll in ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"):
                    if not (args.msvc / dll).is_file():
                        raise FileNotFoundError(args.msvc / dll)
                for path in args.msvc.glob("*.dll"):
                    stage_file(path, stage / path.name)
            stage_file(ROOT / "LICENSE", stage / "LICENSE")
            stem = f"speech-desktop-{args.version}-windows-x64.zip"
            options = []
        else:
            stage_backend(args, stage)
            stem = f"backend-{args.asset}-{args.version}-windows-x64.7z"
            options = ["-v1900m", "-mx=1", "-mmt=4"]
        subprocess.run([args.seven_zip, "a", *options, work / stem, "."],
                       cwd=stage, check=True)
        archives = sorted(work.glob(f"{stem}*"))
        subprocess.run([args.seven_zip, "t", archives[0]], check=True)
        moves = [(archive, output / archive.name) for archive in archives]
        if len(moves) == 1 and moves[0][1].suffix == ".001":
            moves = [(moves[0][0], output / stem)]
        if list(output.glob(f"{stem}*")):
            raise FileExistsError(output / stem)
        for archive, destination in moves:
            archive.rename(destination)
            print(destination)


if __name__ == "__main__":
    main()
