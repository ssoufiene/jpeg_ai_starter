#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path


DEFAULT_MODEL_DIRS = [
    "VM_common_int",
    "VM_hop",
    "VM_sop",
    "VM_bop",
    "eICCI_bophop_2d020448_20240229",
]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    path = Path(info.name)
    if path.name.endswith(".dvc"):
        return None
    if "__pycache__" in path.parts:
        return None
    return info


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Package official JPEG AI model folders for a GitHub Release asset."
    )
    parser.add_argument("--models-dir", default="models", help="Source folder containing official model dirs.")
    parser.add_argument(
        "--output",
        default="dist/jpeg_ai_official_models.tar.gz",
        help="Output .tar.gz archive path.",
    )
    parser.add_argument(
        "--model-dirs",
        nargs="+",
        default=list(DEFAULT_MODEL_DIRS),
        help="Model folders to include. Default is the inference-only official bundle.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate and print what would be packaged.")
    args = parser.parse_args()

    models_dir = Path(args.models_dir).resolve()
    output = Path(args.output).resolve()
    missing = [name for name in args.model_dirs if not (models_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing required model folders under {models_dir}: {', '.join(missing)}"
        )

    print("Packaging official JPEG AI model folders:")
    for name in args.model_dirs:
        print(f"  {models_dir / name}")
    print(f"Output: {output}")

    if args.dry_run:
        return 0

    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as tar:
        for name in args.model_dirs:
            tar.add(models_dir / name, arcname=f"models/{name}", filter=tar_filter)

    size_mb = output.stat().st_size / (1024 * 1024)
    sha = file_sha256(output)
    sha_path = output.with_suffix(output.suffix + ".sha256")
    sha_path.write_text(f"{sha}  {output.name}\n")
    print(f"Wrote {output} ({size_mb:.1f} MB)")
    print(f"SHA256: {sha}")
    print(f"Wrote {sha_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
