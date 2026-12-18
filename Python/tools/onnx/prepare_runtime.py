"""Install the pinned native runtime in this backend for distribution or local use."""
import hashlib
from pathlib import Path
import platform
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

PACKAGES = [
    ("microsoft.ml.onnxruntime", "1.31.1",
     "6871ccbc97f3d5bdb4095a1dcec33aa78d56f6ed8de5980ef5fa1d9f2e7c679a",
     ["onnxruntime", "onnxruntime_providers_shared"]),
    ("microsoft.ml.onnxruntime.ep.webgpu", "0.6.0",
     "ec1123d85edff3dd4aa6ed40adcf55df6d69c60319f4430732d930e3db5f83e7",
     ["onnxruntime_providers_webgpu"]),
]


def install(dest, cache, *, webgpu=False):
    system = {"Windows": "win", "Linux": "linux"}[platform.system()]
    arch = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}[
        platform.machine().lower()]
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for package, version, digest, libs in (PACKAGES if webgpu else PACKAGES[:1]):
            filename = f"{package}.{version}.nupkg"
            archive = cache / filename if cache else stage / filename
            if not cache:
                url = f"https://api.nuget.org/v3-flatcontainer/{package}/{version}/{filename}"
                with urlopen(url, timeout=120) as response, archive.open("wb") as output:
                    shutil.copyfileobj(response, output)
            with archive.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                    raise ValueError(f"SHA-256 mismatch for {filename}")
            with ZipFile(archive) as bundle:
                for lib in libs:
                    name = f"{lib}.dll" if system == "win" else f"lib{lib}.so"
                    member = f"runtimes/{system}-{arch}/native/{name}"
                    with bundle.open(member) as source, (stage / name).open("wb") as output:
                        shutil.copyfileobj(source, output)
                for notice in ["LICENSE", "ThirdPartyNotices.txt"]:
                    (stage / f"{package}-{notice}").write_bytes(bundle.read(notice))
        for file in stage.iterdir():
            if file.suffix != ".nupkg":
                file.replace(dest / file.name)
