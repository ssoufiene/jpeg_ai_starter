#!/usr/bin/env python3
"""Evaluate original and anchor-wise fine-tuned JPEG AI models with actual bitstreams."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.shared_rd_eval import (
    compute_psnr,
    compute_ssim,
    load_rgb_image,
    rate_match_deltas,
    rate_match_summary,
    summarize_curves,
)


DEFAULT_RATE_POINTS = [12, 25, 50, 75, 100]
DEFAULT_EXCLUDE_IMAGES = ["024_img.png", "037_img.png", "044_img.png"]
ANCHOR_BY_RATE_POINT = {
    12: "0.002",
    25: "0.012",
    50: "0.075",
    75: "0.075",
    100: "0.5",
}


def candidate_cuda_lib_dirs() -> list[str]:
    pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_roots = [
        Path(sys.prefix) / "lib" / pyver / "site-packages",
        Path(sys.exec_prefix) / "lib" / pyver / "site-packages",
        Path(sys.executable).resolve().parents[1] / "lib" / pyver / "site-packages",
    ]
    lib_dirs = []
    seen = set()
    for site_packages in site_roots:
        nvidia_root = site_packages / "nvidia"
        if not nvidia_root.exists():
            continue
        for path in nvidia_root.glob("*/lib"):
            path_str = str(path)
            if path_str not in seen:
                seen.add(path_str)
                lib_dirs.append(path_str)
    return lib_dirs


def extend_ld_library_path() -> None:
    lib_dirs = candidate_cuda_lib_dirs()
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    merged = [path for path in lib_dirs if path]
    if existing:
        merged.append(existing)
    os.environ["LD_LIBRARY_PATH"] = ":".join(merged)
    # The reference software loads trusted local entropy-coding cache files that
    # contain NumPy objects. PyTorch 2.6+ defaults torch.load to weights_only=True.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run the JPEG AI reference encoder for original and fine-tuned anchor "
            "model directories, parse actual codestream bpp from .bits files, and "
            "write RD/rate-matched comparison CSVs."
        )
    )
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "examples" / "cellpose" / "test"))
    parser.add_argument("--image-glob", default="*_img.png")
    parser.add_argument("--max-images", type=int, default=0, help="0 means all images")
    parser.add_argument(
        "--min-image-size",
        type=int,
        default=161,
        help=(
            "Exclude images whose width or height is smaller than this. "
            "HOP/tools-on MS-SSIM filtering fails for sides <= 160. Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--exclude-images",
        nargs="*",
        default=list(DEFAULT_EXCLUDE_IMAGES),
        help=(
            "Image basenames to exclude from evaluation. Defaults to the known "
            "microscopy crops that fail in HOP/tools-on high-rate filters. Pass "
            "this option with no values to disable explicit excludes."
        ),
    )
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "results" / "jpeg_ai_anchor_actual_rd"))
    parser.add_argument("--original-models-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument(
        "--finetuned-models-dir",
        default=str(REPO_ROOT / "models_cellpose_qwen_anchors"),
    )
    parser.add_argument("--baseline-model", default="original_anchor")
    parser.add_argument("--candidate-model", default="finetuned_anchor")
    parser.add_argument("--rate-points", nargs="+", type=int, default=list(DEFAULT_RATE_POINTS))
    parser.add_argument(
        "--target-bpps",
        nargs="+",
        type=float,
        default=None,
        help="Actual bpp values for interpolation. Defaults to five points across measured overlap.",
    )
    parser.add_argument("--auto-target-count", type=int, default=5)
    parser.add_argument("--cfg", nargs="+", default=["./cfg/tools_on.json", "./cfg/profiles/high.json"])
    parser.add_argument(
        "--common-model-name",
        default=None,
        help=(
            "Override model.CCS_SGMM.tools_common.model_common.common_modules.ckpt_model_name. "
            "Leave unset for the HOP/tools_on default, VM_common_int."
        ),
    )
    parser.add_argument("--gpu-greedy", action="store_true")
    parser.add_argument("--gpu-ids", default=None)
    parser.add_argument("--gpu-max", type=int, default=None)
    parser.add_argument("--only-cpu", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume-eval", action="store_true")
    parser.add_argument("--skip-loading-error", action="store_true")
    parser.add_argument("--skip-original", action="store_true")
    parser.add_argument("--skip-finetuned", action="store_true")
    parser.add_argument("--reuse-metrics", action="store_true")
    return parser.parse_args()


def list_eval_images(
    data_dir: Path,
    image_glob: str,
    max_images: int,
    min_image_size: int,
    exclude_images: list[str],
) -> tuple[list[Path], list[dict]]:
    images = sorted(data_dir.glob(image_glob))
    excluded = []
    exclude_set = set(exclude_images or [])
    if exclude_set:
        filtered = []
        for image_path in images:
            if image_path.name in exclude_set:
                excluded.append(
                    {
                        "image_name": image_path.name,
                        "width": None,
                        "height": None,
                        "reason": "explicitly excluded",
                    }
                )
            else:
                filtered.append(image_path)
        images = filtered
    if min_image_size > 0:
        filtered = []
        for image_path in images:
            with Image.open(image_path) as image:
                width, height = image.size
            if width < min_image_size or height < min_image_size:
                excluded.append(
                    {
                        "image_name": image_path.name,
                        "width": width,
                        "height": height,
                        "reason": f"min(width,height) < {min_image_size}",
                    }
                )
            else:
                filtered.append(image_path)
        images = filtered
    if max_images > 0:
        images = images[:max_images]
    if not images:
        raise FileNotFoundError(f"No images matching {image_glob!r} in {data_dir}")
    if excluded:
        print(f"Excluded {len(excluded)} images before evaluation:")
        for item in excluded[:10]:
            size = (
                f" ({item['width']}x{item['height']})"
                if item["width"] is not None and item["height"] is not None
                else ""
            )
            print(f"  {item['image_name']}{size}: {item['reason']}")
        if len(excluded) > 10:
            print(f"  ... {len(excluded) - 10} more")
    return images, excluded


def build_eval_command(
    args,
    models_dir: Path,
    raw_output_dir: Path,
    images: list[Path],
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "src.reco.scripts.eval",
        "--coding_type",
        "enc",
        "--in_dir",
        str(Path(args.data_dir)),
        "--out_dir",
        str(raw_output_dir),
        "-target_bpps",
        *[str(x) for x in args.rate_points],
        "--models_dir_name",
        str(models_dir),
        "--cfg",
        *args.cfg,
        "--imgs",
        *[p.name for p in images],
    ]
    if args.common_model_name:
        cmd.extend(
            [
                "-model.CCS_SGMM.tools_common.model_common.common_modules.ckpt_model_name",
                args.common_model_name,
            ]
        )
    if args.gpu_greedy:
        cmd.append("--gpu_greedy")
    if args.gpu_ids:
        cmd.extend(["--gpu_ids", args.gpu_ids])
    if args.gpu_max is not None:
        cmd.extend(["--gpu_max", str(args.gpu_max)])
    if args.only_cpu:
        cmd.append("--only_cpu")
    if args.overwrite:
        cmd.append("--overwrite")
    if args.resume_eval:
        cmd.append("--resume_eval")
    if args.skip_loading_error:
        cmd.append("--skip_loading_error")
    return cmd


def run_reference_eval(args, label: str, models_dir: Path, images: list[Path], output_dir: Path) -> Path:
    raw_output_dir = output_dir / "reference_eval" / label
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    failed_path = raw_output_dir / "failed.logs"
    if failed_path.exists():
        failed_path.unlink()
    cmd = build_eval_command(args, models_dir, raw_output_dir, images)
    log_path = output_dir / f"{label}_eval_command.log"
    log_path.write_text(" ".join(cmd) + "\n")
    print(f"[{label}] running reference eval for {len(images)} images at rates {args.rate_points}")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True, env=os.environ.copy())
    if failed_path.exists() and failed_path.read_text().strip():
        failed_text = failed_path.read_text().strip().splitlines()
        tail = "\n".join(failed_text[-5:])
        raise RuntimeError(f"Reference evaluation wrote failures for {label}:\n{tail}")
    return raw_output_dir


def parse_float(value: str):
    if value in {"None", "NO", "No"}:
        return np.nan
    try:
        return float(value)
    except ValueError:
        return np.nan


def recover_image_name(rec_name: str, image_names: list[str]) -> tuple[str | None, int | None]:
    stem = Path(rec_name).stem
    match = re.search(r"_(\d{3})$", stem)
    if not match:
        return None, None
    rate_point = int(match.group(1))
    base = stem[: match.start()]
    for image_name in sorted(image_names, key=len, reverse=True):
        image_stem = Path(image_name).stem
        if base.endswith(image_stem):
            return image_name, rate_point
    return None, rate_point


def parse_summary(
    raw_output_dir: Path,
    model_label: str,
    images: list[Path],
) -> pd.DataFrame:
    summary_path = raw_output_dir / "summary.txt"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing reference summary: {summary_path}")

    image_by_name = {p.name: p for p in images}
    rows = []
    for line in summary_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("NO metrics") or line.startswith("No_"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue

        rec_name = parts[0]
        image_name, rate_point = recover_image_name(rec_name, list(image_by_name))
        if image_name is None or rate_point is None:
            continue

        original_rgb = load_rgb_image(image_by_name[image_name])
        rec_path = raw_output_dir / "rec" / rec_name
        rec_rgb = load_rgb_image(rec_path) if rec_path.exists() else None

        psnr_rgb = np.nan
        ssim_rgb = np.nan
        if rec_rgb is not None:
            rec_rgb = rec_rgb[: original_rgb.shape[0], : original_rgb.shape[1], :]
            psnr_rgb = compute_psnr(original_rgb, rec_rgb)
            ssim_rgb = compute_ssim(original_rgb, rec_rgb)

        anchor = ANCHOR_BY_RATE_POINT.get(rate_point, str(rate_point))
        rows.append(
            {
                "model": model_label,
                "image_name": image_name,
                "reconstruction_name": rec_name,
                "target_rate_point": rate_point,
                "anchor": anchor,
                "beta": float(anchor),
                "bpp": parse_float(parts[1]),
                "msssim_y": parse_float(parts[2]),
                "psnr_y": parse_float(parts[3]),
                "psnr_u": parse_float(parts[4]),
                "psnr_v": parse_float(parts[5]) if len(parts) > 5 else np.nan,
                "psnr_rgb": psnr_rgb,
                "ssim_rgb": ssim_rgb,
            }
        )
    if not rows:
        raise RuntimeError(f"No metric rows parsed from {summary_path}")
    return pd.DataFrame(rows).drop_duplicates(
        subset=["model", "image_name", "target_rate_point"],
        keep="first",
    )


def automatic_target_bpps(df: pd.DataFrame, baseline_model: str, candidate_model: str, count: int) -> list[float]:
    curve_df = summarize_curves(df)
    baseline = curve_df[curve_df["model"] == baseline_model]
    candidate = curve_df[curve_df["model"] == candidate_model]
    if baseline.empty or candidate.empty:
        return []
    lo = max(float(baseline["bpp"].min()), float(candidate["bpp"].min()))
    hi = min(float(baseline["bpp"].max()), float(candidate["bpp"].max()))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi < lo:
        return []
    if hi == lo or count <= 1:
        return [lo]
    return [float(x) for x in np.linspace(lo, hi, count)]


def write_outputs(
    df: pd.DataFrame,
    output_dir: Path,
    target_bpps: list[float],
    baseline_model: str,
    candidate_model: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    curve_path = output_dir / "curve_summary.csv"
    target_path = output_dir / "target_summary.csv"
    delta_path = output_dir / "target_deltas.csv"

    curve_df = summarize_curves(df)
    target_df = rate_match_summary(df, target_bpps=target_bpps)
    delta_df = rate_match_deltas(
        target_df,
        baseline_model=baseline_model,
        candidate_model=candidate_model,
    )

    df.to_csv(metrics_path, index=False)
    curve_df.to_csv(curve_path, index=False)
    target_df.to_csv(target_path, index=False)
    delta_df.to_csv(delta_path, index=False)
    return {
        "metrics": metrics_path,
        "curve_summary": curve_path,
        "target_summary": target_path,
        "target_deltas": delta_path,
    }


def main() -> int:
    extend_ld_library_path()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    excluded_images = []
    if args.reuse_metrics:
        df = pd.read_csv(output_dir / "metrics.csv")
        images, excluded_images = list_eval_images(
            Path(args.data_dir),
            args.image_glob,
            args.max_images,
            args.min_image_size,
            args.exclude_images,
        )
    else:
        images, excluded_images = list_eval_images(
            Path(args.data_dir),
            args.image_glob,
            args.max_images,
            args.min_image_size,
            args.exclude_images,
        )
        frames = []
        if not args.skip_original:
            raw_original = run_reference_eval(
                args,
                args.baseline_model,
                Path(args.original_models_dir),
                images,
                output_dir,
            )
            frames.append(parse_summary(raw_original, args.baseline_model, images))
        if not args.skip_finetuned:
            raw_finetuned = run_reference_eval(
                args,
                args.candidate_model,
                Path(args.finetuned_models_dir),
                images,
                output_dir,
            )
            frames.append(parse_summary(raw_finetuned, args.candidate_model, images))
        if not frames:
            raise ValueError("Nothing to evaluate: both --skip-original and --skip-finetuned were set")
        df = pd.concat(frames, ignore_index=True)

    target_bpps = args.target_bpps
    if target_bpps is None:
        target_bpps = automatic_target_bpps(
            df,
            args.baseline_model,
            args.candidate_model,
            args.auto_target_count,
        )

    paths = write_outputs(df, output_dir, target_bpps, args.baseline_model, args.candidate_model)
    manifest = {
        "data_dir": args.data_dir,
        "image_glob": args.image_glob,
        "min_image_size": args.min_image_size,
        "exclude_images": args.exclude_images,
        "images": [p.name for p in images],
        "excluded_images": excluded_images,
        "original_models_dir": args.original_models_dir,
        "finetuned_models_dir": args.finetuned_models_dir,
        "rate_points": args.rate_points,
        "target_bpps": target_bpps,
        "rate_source": "actual_codestream_bytes",
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print("Saved JPEG AI anchor actual-RD outputs:")
    for key, path in paths.items():
        print(f"  {key}: {path}")
    print("\nCurve summary:")
    print(pd.read_csv(paths["curve_summary"]).to_string(index=False))
    print("\nTarget deltas:")
    try:
        delta_df = pd.read_csv(paths["target_deltas"])
        if delta_df.empty:
            print("(no deltas; both baseline and candidate models are needed)")
        else:
            print(delta_df.to_string(index=False))
    except pd.errors.EmptyDataError:
        print("(no deltas; both baseline and candidate models are needed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
