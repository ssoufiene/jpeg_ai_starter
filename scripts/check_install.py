#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import platform
import sys
import sysconfig
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MODEL_DIRS = [
    "VM_common_int",
    "VM_hop",
    "VM_sop",
    "VM_bop",
    "eICCI_bophop_2d020448_20240229",
]


def status(name: str, ok: bool, detail: str = "") -> None:
    marker = "OK" if ok else "MISSING"
    suffix = f" - {detail}" if detail else ""
    print(f"[{marker}] {name}{suffix}")


def info(name: str, detail: str = "") -> None:
    suffix = f" - {detail}" if detail else ""
    print(f"[INFO] {name}{suffix}")


def import_check(module: str) -> bool:
    try:
        importlib.import_module(module)
    except Exception as exc:
        status(f"import {module}", False, str(exc))
        return False
    status(f"import {module}", True)
    return True


def check_native_extension(name: str, directory: Path) -> bool:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    expected = directory / f"{name}{ext_suffix}"
    if expected.exists():
        status(f"native extension {name}{ext_suffix}", True, str(expected))
        return True

    matches = sorted(directory.glob(f"{name}*.so"))
    detail = f"expected {expected}"
    if matches:
        detail += "; found stale/other ABI builds: " + ", ".join(str(p) for p in matches)
    status(f"native extension {name}{ext_suffix or '*.so'}", False, detail)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a JPEG AI Starter install.")
    parser.add_argument("--strict", action="store_true", help="Return nonzero if optional model folders are missing.")
    parser.add_argument("--mode", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--models-dir", default="models")
    args = parser.parse_args()

    print("JPEG AI Starter install check")
    print(f"repo: {REPO_ROOT}")
    print(f"python: {sys.version.split()[0]} ({platform.platform()})")

    ok = True
    for module in ["numpy", "pandas", "PIL", "cv2", "pybind11", "torch"]:
        ok = import_check(module) and ok

    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"torch cuda build: {torch.version.cuda}")
        cuda_ok = bool(torch.cuda.is_available())
        if args.mode == "gpu":
            status("CUDA visible to torch", cuda_ok)
            if cuda_ok:
                print(f"gpu: {torch.cuda.get_device_name(0)}")
            else:
                ok = False
        elif args.mode == "cpu":
            if cuda_ok:
                info("CUDA visible to torch", f"{torch.cuda.get_device_name(0)}; CPU mode can still run with --cpu")
            else:
                info("CUDA visible to torch", "not required for CPU install")
        else:
            if cuda_ok:
                status("CUDA visible to torch", True)
                print(f"gpu: {torch.cuda.get_device_name(0)}")
            else:
                info("CUDA visible to torch", "not visible; use --mode cpu if this is intentional")
    except Exception as exc:
        status("torch CUDA check", False, str(exc))
        ok = False

    native_extensions = [
        ("ans", REPO_ROOT / "src/codec/entropy_coding/lib_wrappers/mans"),
        ("ec_direct", REPO_ROOT / "src/codec/entropy_coding/lib_wrappers/direct"),
    ]
    for name, directory in native_extensions:
        ok = check_native_extension(name, directory) and ok

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    for module in ["src.reco.coders.encoder", "src.reco.coders.decoder"]:
        ok = import_check(module) and ok

    models_dir = (REPO_ROOT / args.models_dir).resolve()
    missing_models = [name for name in REQUIRED_MODEL_DIRS if not (models_dir / name).exists()]
    if missing_models:
        status("JPEG AI inference model folders", False, ", ".join(missing_models))
        print("See MODEL_SETUP.md for the expected checkpoint layout.")
        if args.strict:
            ok = False
    else:
        status("JPEG AI inference model folders", True, str(models_dir))

    train_root = models_dir / "VM_common" / "train_stages" / "MSE_VariableRate_12"
    if train_root.exists():
        status("JPEG AI training checkpoint root", True, str(train_root))
    else:
        info("JPEG AI training checkpoint root", "not installed; needed only for fine-tuning")

    print()
    if ok:
        print("Install check passed.")
    else:
        print("Install check found issues. See the messages above.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
