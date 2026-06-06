#!/usr/bin/env python3
"""Launch generic JPEG AI fine-tuning separately for each anchor beta."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHORS = ["0.002", "0.012", "0.075", "0.5"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run scripts/fine_tune_dataset.py once per JPEG AI anchor. The default "
            "freezes analysis, entropy, and gain/rate-control modules, updating "
            "the synthesis/decoder side first for stabler bitrate behavior."
        )
    )
    parser.add_argument("--anchors", nargs="+", default=list(DEFAULT_ANCHORS))
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "train"))
    parser.add_argument("--image-glob", nargs="+", default=["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"])
    parser.add_argument("--exclude-glob", nargs="*", default=["*_masks.png", "*_mask.png", "*mask*.png"])
    parser.add_argument("--output-root", default=str(REPO_ROOT / "train_results_dataset_anchors"))
    parser.add_argument(
        "--resume-root",
        default=str(REPO_ROOT / "models" / "VM_common" / "train_stages" / "MSE_VariableRate_12"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="CPU smoke mode; not recommended for real fine-tuning.")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--crop-number", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--max-train-steps", type=int, default=0, help="0 means full epoch")
    parser.add_argument(
        "--frozen-part",
        nargs="*",
        default=["analysis", "entropy", "gain_unit"],
        help="Parts to freeze; default is decoder/synthesis-only fine-tuning.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running training.")
    return parser.parse_args()


def build_command(args, anchor: str) -> list[str]:
    output_dir = Path(args.output_root) / anchor
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "fine_tune_dataset.py"),
        "--data-dir",
        args.data_dir,
        "--output-dir",
        str(output_dir),
        "--resume-root",
        args.resume_root,
        "--betas",
        anchor,
        "--resume-beta",
        anchor,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--workers",
        str(args.workers),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--val-count",
        str(args.val_count),
        "--seed",
        str(args.seed),
        "--save-every",
        str(args.save_every),
        "--crop-size",
        str(args.crop_size),
        "--crop-number",
        str(args.crop_number),
        "--max-grad-norm",
        str(args.max_grad_norm),
        "--max-train-steps",
        str(args.max_train_steps),
        "--image-glob",
        *args.image_glob,
        "--exclude-glob",
        *args.exclude_glob,
    ]
    if args.amp:
        cmd.append("--amp")
    if args.cpu:
        cmd.append("--cpu")
    if args.frozen_part:
        cmd.append("--frozen-part")
        cmd.extend(args.frozen_part)
    return cmd


def write_manifest(args, commands: dict[str, list[str]]) -> None:
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "mode": "anchor_wise",
        "anchors": args.anchors,
        "data_dir": args.data_dir,
        "image_glob": args.image_glob,
        "exclude_glob": args.exclude_glob,
        "resume_root": args.resume_root,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "val_count": args.val_count,
        "frozen_part": args.frozen_part,
        "commands": commands,
    }
    (output_root / "anchor_finetune_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> int:
    args = parse_args()
    commands = {anchor: build_command(args, anchor) for anchor in args.anchors}
    write_manifest(args, commands)

    for anchor, cmd in commands.items():
        print(f"\n[anchor {anchor}] {' '.join(cmd)}")
        if args.dry_run:
            continue
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
