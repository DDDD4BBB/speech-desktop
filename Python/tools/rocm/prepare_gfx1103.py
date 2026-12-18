"""Assemble the optional Windows gfx1103 native runtime from local release artifacts."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT.parent / "Rust" / "backends" / "rocm"
DIGEST = "b2a96f35fcc41cc504869583d51f5c5cd475cad5093f602e0ed67fbca5b220ad"
VERSION = "10.1.0a20260822"


def link_tree(source, dest):
    for path in source.rglob("*"):
        if path.is_file():
            output = dest / path.relative_to(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            if not output.exists():
                try:
                    os.link(path, output)
                except OSError:
                    shutil.copy2(path, output)


def install(archive, sdk, seven_zip):
    if os.name != "nt" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("This package requires Windows x64")
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != DIGEST:
            raise ValueError("Unexpected build.7z SHA-256")
    for package in ("core", "libraries", "device_gfx1103"):
        if not (sdk / f"rocm_sdk_{package}-{VERSION}.dist-info/METADATA").is_file():
            raise ValueError(f"Missing ROCm SDK {package} {VERSION}")
    runtime = BACKEND / "runtime"
    runtime.mkdir(exist_ok=True)
    destination = runtime / "gfx1103"
    if destination.exists():
        raise FileExistsError(f"Runtime already installed in {destination}")
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        stage = Path(tmp)
        package = stage / "package"
        subprocess.run([seven_zip, "x", "-y", f"-o{stage / 'archive'}", archive], check=True)
        for component in ["core", "libraries"]:
            link_tree(sdk / f"_rocm_sdk_{component}", package)
        link_tree(stage / "archive" / "bin", package / "bin")
        for required in [
            "bin/amdhip64_7.dll", "bin/rocblas.dll", "bin/migraphx_c.dll",
            "bin/migraphx_gpu.dll",
            "bin/rocblas/library/TensileLibrary_lazy_gfx1103.dat",
            ".kpack/blas_lib_gfx1103.kpack",
        ]:
            if not (package / required).is_file():
                raise FileNotFoundError(f"Incomplete gfx1103 runtime: {required}")
        package.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("sdk", type=Path)
    parser.add_argument("--seven-zip", default="7z")
    args = parser.parse_args()
    install(args.archive, args.sdk, args.seven_zip)
