"""Build and install TensorRT engines for a local NVIDIA GPU."""

import argparse
import ctypes
import msvcrt
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = ROOT / "Rust"
BACKENDS = (WORKSPACE if (WORKSPACE / "Cargo.toml").is_file() else ROOT) / "backends"
BACKEND = BACKENDS / "cuda"
BUNDLED_ONNX = BACKEND / "onnx"
VARIANTS = ("ctc", "rnnt", "ssl")
RNNT_HEADS = [f"{head}_{part}" for head in ("e2e", "raw") for part in ("predict", "joint")]


def model_files(model, variant):
    assets = [model / name for name in ("config.json", "revision.txt", "LICENSE")]
    graphs = sorted(
        path for path in model.glob("encoder_*.onnx")
        if re.fullmatch(r"encoder_\d+_(0|160|320|640)", path.stem)
    )
    if not any(path.stem.endswith("_0") for path in graphs):
        raise ValueError(f"No batch encoder profiles in {model}")

    heads = RNNT_HEADS if variant == "rnnt" else ["e2e", "raw"]
    if variant == "rnnt":
        assets.extend(model / f"{head}_tokenizer.model" for head in ("e2e", "raw"))
        graphs.extend(model / f"{name}.onnx" for name in heads)
    # CTC batch encoders already include the recognition heads.
    if variant != "ssl":
        for context in (160, 320, 640):
            stream = model / f"stream_{context}ms"
            if stream.is_dir():
                graphs.extend(stream / f"{name}.onnx" for name in ("frontend", "step", *heads))
    for path in [*assets, *graphs]:
        if not path.is_file():
            raise FileNotFoundError(path)
    return assets, graphs


class Adapter:
    def __init__(self, path):
        os.environ["PATH"] = os.pathsep.join((str(path.parent), str(ROOT), os.environ.get("PATH", "")))
        self.library = ctypes.CDLL(str(path), winmode=0x8)
        handle = ctypes.c_void_p
        integer = ctypes.POINTER(ctypes.c_int)
        chars = ctypes.POINTER(ctypes.c_char)
        self.error = self.library.speech_cuda_v1_error
        self.error.restype = ctypes.c_char_p
        self.count = self.library.speech_cuda_v1_count
        self.count.argtypes = [integer]
        self.device = self.library.speech_cuda_v1_device
        self.device.argtypes = [ctypes.c_int, chars, chars]
        self.open = self.library.speech_cuda_v1_open
        self.open.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(handle), integer]
        self.close = self.library.speech_cuda_v1_close
        self.close.argtypes = [handle]
        self.close.restype = None

    def check(self, status):
        if status:
            raise RuntimeError(self.error().decode("utf-8", errors="replace"))

    def device_info(self, index):
        name, key = ctypes.create_string_buffer(256), ctypes.create_string_buffer(33)
        self.check(self.device(index, name, key))
        return name.value.decode("utf-8", errors="replace"), key.value.decode("ascii")

    def list_devices(self):
        count = ctypes.c_int()
        self.check(self.count(ctypes.byref(count)))
        for index in range(count.value):
            name, _ = self.device_info(index)
            print(f"CUDA.{index}: {name}")

    def validate(self, device, path):
        graph = ctypes.c_void_p()
        counts = (ctypes.c_int * 2)()
        self.check(self.open(device, str(path).encode("utf-8"), ctypes.byref(graph), counts))
        self.close(graph)


def install(source, device, variants, adapter):
    builder = BACKEND / "runtime" / "speech-cuda-prepare.exe"
    _, key = adapter.device_info(device)
    if not re.fullmatch(r"[0-9a-f]{32}", key):
        raise ValueError(f"Invalid CUDA device UUID: {key!r}")

    root = BACKEND / "devices" / key
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for variant in variants:
            model = source / variant
            assets, graphs = model_files(model, variant)
            target = models / variant
            backup = root / f"{variant}.previous"
            if backup.exists():
                if target.exists():
                    shutil.rmtree(backup)
                else:
                    backup.rename(target)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp)
                for path in graphs:
                    output = (stage / path.relative_to(model)).with_suffix(".engine")
                    output.parent.mkdir(parents=True, exist_ok=True)
                    print(f"Building {variant}/{path.relative_to(model)} for CUDA.{device}", flush=True)
                    subprocess.run([builder, str(device), path, output], check=True)
                    try:
                        adapter.validate(device, output)
                    except RuntimeError as error:
                        raise RuntimeError(f"{path}: {error}") from error
                for path in assets:
                    shutil.copy2(path, stage / path.name)
                if target.exists():
                    target.rename(backup)
                try:
                    stage.rename(target)
                except OSError:
                    if backup.exists():
                        backup.rename(target)
                    raise
                if backup.exists():
                    shutil.rmtree(backup)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--device", type=int, help="N in CUDA.N")
    mode.add_argument("--devices", action="store_true", help="list CUDA GPUs")
    default_source = BUNDLED_ONNX if BUNDLED_ONNX.is_dir() else BACKENDS / "vulkan" / "models"
    parser.add_argument("--source", type=Path, default=default_source)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS)
    args = parser.parse_args()
    if args.devices:
        Adapter(BACKEND / "runtime" / "speech_cuda_adapter.dll").list_devices()
        raise SystemExit(0)
    source = args.source.resolve()
    variants = args.variants or [name for name in VARIANTS if (source / name / "config.json").is_file()]
    if not variants:
        parser.error(f"No exported models in {source}")
    if not 0 <= args.device <= 2147483647:
        parser.error("--device must be a nonnegative 32-bit integer")
    install(source, args.device, dict.fromkeys(variants),
            Adapter(BACKEND / "runtime" / "speech_cuda_adapter.dll"))
