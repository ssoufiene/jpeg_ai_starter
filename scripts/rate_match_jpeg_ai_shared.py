#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch.distributed as dist

REPO_ROOT_LOCAL = Path(__file__).resolve().parents[1]
if str(REPO_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_LOCAL))

from scripts.shared_rd_eval import (
    DEFAULT_BETAS,
    DEFAULT_TARGET_BPPS,
    REPO_ROOT,
    rate_match_deltas,
    rate_match_summary,
    run_shared_comparison,
    save_rate_match_outputs,
    summarize_curves,
)


def default_baseline_checkpoint() -> Path:
    return REPO_ROOT / "models" / "VM_common" / "train_stages" / "MSE_VariableRate_12" / "0.002" / "best.pth"


def default_finetuned_checkpoint() -> Path:
    candidates = [
        REPO_ROOT / "train_results" / "dataset_shared" / "best.pth",
        REPO_ROOT / "train_results" / "dataset_shared" / "final_shared.pth",
        REPO_ROOT / "train_results_dataset" / "best.pth",
        REPO_ROOT / "train_results_dataset" / "final_shared.pth",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def parse_float_list(values: list[str]) -> list[float]:
    out = []
    for value in values:
        out.extend(float(part) for part in value.split(",") if part)
    return out


def parse_str_list(values: list[str]) -> list[str]:
    out = []
    for value in values:
        out.extend(part for part in value.split(",") if part)
    return out


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate original vs fine-tuned JPEG AI shared checkpoints over a beta grid, "
            "then summarize the curves at matched estimated-bpp targets."
        )
    )
    parser.add_argument("--baseline-checkpoint", type=str, default=str(default_baseline_checkpoint()))
    parser.add_argument("--finetuned-checkpoint", type=str, default=str(default_finetuned_checkpoint()))
    parser.add_argument("--data-dir", type=str, default=str(REPO_ROOT / "examples" / "cellpose" / "test"))
    parser.add_argument("--output-dir", type=str, default=str(REPO_ROOT / "results" / "jpeg_ai_rate_match_shared"))
    parser.add_argument("--image-glob", type=str, default="*_img.png")
    parser.add_argument("--betas", nargs="+", default=list(DEFAULT_BETAS), help="Beta grid, accepts spaces or comma lists.")
    parser.add_argument(
        "--baseline-betas",
        nargs="+",
        default=None,
        help="Optional beta grid for the original checkpoint. Defaults to --betas.",
    )
    parser.add_argument(
        "--finetuned-betas",
        nargs="+",
        default=None,
        help="Optional beta grid for the fine-tuned checkpoint. Defaults to --betas.",
    )
    parser.add_argument(
        "--target-bpps",
        nargs="+",
        default=[str(x) for x in DEFAULT_TARGET_BPPS],
        help="Target bpp values for interpolation, accepts spaces or comma lists.",
    )
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images.")
    parser.add_argument("--num-example-images", type=int, default=3)
    parser.add_argument(
        "--reuse-metrics",
        action="store_true",
        help="Skip evaluation and rebuild summaries from an existing metrics.csv in output-dir.",
    )
    return parser.parse_args()


def require_checkpoint(path: str, label: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{label} checkpoint not found: {path}")


def write_manifest(
    args,
    betas: list[str],
    baseline_betas: list[str],
    finetuned_betas: list[str],
    target_bpps: list[float],
    output_dir: Path,
    row_count: int,
) -> None:
    manifest = {
        "baseline_checkpoint": args.baseline_checkpoint,
        "finetuned_checkpoint": args.finetuned_checkpoint,
        "data_dir": args.data_dir,
        "image_glob": getattr(args, "image_glob", None),
        "output_dir": str(output_dir),
        "betas": betas,
        "baseline_betas": baseline_betas,
        "finetuned_betas": finetuned_betas,
        "target_bpps": target_bpps,
        "max_images": args.max_images,
        "rows": row_count,
        "rate_source": "estimated_bpp_from_likelihoods",
        "note": (
            "This compares the PyTorch shared checkpoints by estimated bpp. "
            "Use official codestream byte sizes once the fine-tuned checkpoint is exported "
            "into the JPEG AI reference model layout."
        ),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    args = parse_args()
    betas = parse_str_list(args.betas)
    baseline_betas = parse_str_list(args.baseline_betas) if args.baseline_betas else list(betas)
    finetuned_betas = parse_str_list(args.finetuned_betas) if args.finetuned_betas else list(betas)
    target_bpps = parse_float_list(args.target_bpps)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.csv"
    if args.reuse_metrics:
        if not metrics_path.exists():
            raise FileNotFoundError(f"Cannot reuse missing metrics file: {metrics_path}")
        df = pd.read_csv(metrics_path)
        examples = {}
    else:
        require_checkpoint(args.baseline_checkpoint, "baseline")
        require_checkpoint(args.finetuned_checkpoint, "fine-tuned")
        max_images = None if args.max_images <= 0 else args.max_images
        df, examples = run_shared_comparison(
            args.baseline_checkpoint,
            args.finetuned_checkpoint,
            args.data_dir,
            betas=betas,
            baseline_betas=baseline_betas,
            finetuned_betas=finetuned_betas,
            max_images=max_images,
            num_example_images=args.num_example_images,
        )

    paths = save_rate_match_outputs(df, examples, output_dir, target_bpps=target_bpps)
    write_manifest(args, betas, baseline_betas, finetuned_betas, target_bpps, output_dir, len(df))

    curve_df = summarize_curves(df)
    target_df = rate_match_summary(df, target_bpps=target_bpps)
    delta_df = rate_match_deltas(target_df)

    print("Saved JPEG AI rate-match outputs:")
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print("\nCurve summary:")
    print(curve_df.to_string(index=False))
    print("\nTarget deltas:")
    print(delta_df.to_string(index=False))


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    finally:
        cleanup_distributed()
