#!/usr/bin/env python3
import json
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.codec.common.colorspace import ColorSpace
from src.train.CCS.acc_train.graph_utils.loss import set_criterion
from src.train.CCS.acc_train.model import Net
from src.train.CCS.acc_train.utils.get_args import get_args


DEFAULT_BETAS = ["0.002", "0.012", "0.075", "0.5"]
DEFAULT_TARGET_BPPS = [3.6, 3.8, 4.0, 4.2, 4.4, 4.6]
METRIC_COLUMNS = ["psnr_rgb", "ssim_rgb", "psnr_y", "psnr_u", "psnr_v"]


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def init_single_process_dist() -> None:
    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(find_free_port()))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, init_method="env://")
    if torch.cuda.is_available():
        torch.cuda.set_device(0)


class ModuleProxy:
    def __init__(self, target):
        object.__setattr__(self, "_target", target)

    def __getattr__(self, name):
        return getattr(self._target, name)

    def __setattr__(self, name, value):
        setattr(self._target, name, value)

    def __call__(self, *args, **kwargs):
        return self._target(*args, **kwargs)


def attach_single_gpu_module_aliases(net: Net) -> None:
    for name in [
        "encoder_Y",
        "encoder_UV",
        "decoder_Y",
        "decoder_UV",
        "vr_vec_Y",
        "vr_vec_UV",
        "context_Y",
    ]:
        module = getattr(net, name)
        if not hasattr(module, "module"):
            module.module = ModuleProxy(module)


def make_eval_args(betas: list[str], amp: bool = False):
    args = get_args([])
    args.local_rank = 0
    args.beta = float(betas[0])
    args.beta_list = ",".join(betas)
    args.amp = amp
    args.overfit = True
    args.use_automatic_testing = False
    args.use_automatic_testing_best = False
    args.generate_test_summary = False
    args.loss_type = "mse"
    return args


def load_shared_model(checkpoint_path: str, betas: list[str] | None = None, amp: bool = False):
    init_single_process_dist()
    betas = betas or list(DEFAULT_BETAS)
    args = make_eval_args(betas, amp=amp)
    net = Net(args)
    net.convert_memory_format(choice=args.mem_format)
    net.resume_weight(str(checkpoint_path), strict=False)
    attach_single_gpu_module_aliases(net)
    net.set_eval_mode()
    criterion = set_criterion(reg_loss_weight=args.l1)
    return net, args, criterion


def list_dataset_images(data_dir: str | Path, image_glob: str = "*.png") -> list[Path]:
    data_dir = Path(data_dir)
    images = sorted(path for path in data_dir.glob(image_glob) if path.is_file())
    if not images:
        raise FileNotFoundError(f"No images matching {image_glob!r} found in {data_dir}")
    return images


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)


def rgb_numpy_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(image_rgb, copy=True)).permute(2, 0, 1).unsqueeze(0).float()


def collapse_recon_tensor(tensor: torch.Tensor, net: Net) -> torch.Tensor:
    if tensor.ndim != 4 or tensor.shape[0] == 1:
        return tensor[:1]
    num_branches = int(getattr(net, "total_loss_comp", tensor.shape[0]))
    if tensor.shape[0] % num_branches != 0:
        return tensor[:1]
    batch = tensor.shape[0] // num_branches
    reshaped = tensor.view(num_branches, batch, tensor.shape[1], tensor.shape[2], tensor.shape[3])
    weights = net.loss_weights.detach().to(device=tensor.device, dtype=tensor.dtype)
    weights = weights / weights.sum()
    collapsed = (reshaped * weights.view(num_branches, 1, 1, 1, 1)).sum(dim=0)
    return collapsed


def rec_data_to_rgb_numpy(rec_data: dict, net: Net) -> np.ndarray:
    x_y = collapse_recon_tensor(rec_data["xY"], net)
    x_cb = collapse_recon_tensor(rec_data["xCb"], net)
    x_cr = collapse_recon_tensor(rec_data["xCr"], net)
    yuv = torch.cat([x_y, x_cb, x_cr], dim=1)
    rgb = ColorSpace.yuv_to_rgb(yuv / 255.0).clamp(0.0, 1.0)
    rgb_uint8 = (rgb * 255.0).round().byte().cpu().squeeze(0).permute(1, 2, 0).numpy()
    return rgb_uint8


def compute_psnr(original_rgb: np.ndarray, recon_rgb: np.ndarray) -> float:
    diff = original_rgb.astype(np.float32) - recon_rgb.astype(np.float32)
    mse = float(np.mean(diff * diff))
    return float(10.0 * np.log10((255.0 * 255.0) / max(mse, 1e-10)))


def compute_ssim(original_rgb: np.ndarray, recon_rgb: np.ndarray) -> float:
    x = rgb_numpy_to_tensor(original_rgb) / 255.0
    y = rgb_numpy_to_tensor(recon_rgb) / 255.0
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    kernel = 11
    mu_x = F.avg_pool2d(x, kernel, stride=1, padding=kernel // 2)
    mu_y = F.avg_pool2d(y, kernel, stride=1, padding=kernel // 2)
    sigma_x = F.avg_pool2d(x * x, kernel, stride=1, padding=kernel // 2) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, kernel, stride=1, padding=kernel // 2) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, kernel, stride=1, padding=kernel // 2) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    )
    return float(ssim_map.mean().item())


def evaluate_image(net: Net, args, criterion, image_path: str | Path, beta: str) -> dict:
    original_rgb = load_rgb_image(image_path)
    x = rgb_numpy_to_tensor(original_rgb)
    with torch.no_grad():
        result = net.val_forward_to_loss(x, criterion, float(beta), args, amp=args.amp)
    if result is None:
        raise RuntimeError(f"Validation skipped for image {image_path}")
    recon_rgb = rec_data_to_rgb_numpy(result["rec_data"], net)
    recon_rgb = recon_rgb[: original_rgb.shape[0], : original_rgb.shape[1], :]
    return {
        "image_name": Path(image_path).name,
        "beta": float(beta),
        "bpp": float(result["Rate"]) + float(result["Hyper_rate"]),
        "rate": float(result["Rate"]),
        "hyper_rate": float(result["Hyper_rate"]),
        "psnr_rgb": compute_psnr(original_rgb, recon_rgb),
        "ssim_rgb": compute_ssim(original_rgb, recon_rgb),
        "psnr_y": float(result["Y_PSNR"]),
        "psnr_u": float(result["U_PSNR"]),
        "psnr_v": float(result["V_PSNR"]),
        "original_rgb": original_rgb,
        "recon_rgb": recon_rgb,
    }


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    model_name: str,
    image_paths: list[str | Path],
    betas: list[str] | None = None,
    example_image_names: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    betas = betas or list(DEFAULT_BETAS)
    net, args, criterion = load_shared_model(str(checkpoint_path), betas=betas, amp=False)
    rows = []
    examples = {}
    example_image_names = set(example_image_names or [])
    try:
        for image_path in image_paths:
            for beta in betas:
                row = evaluate_image(net, args, criterion, image_path, beta)
                row["model"] = model_name
                rows.append({k: v for k, v in row.items() if k not in {"original_rgb", "recon_rgb"}})
                if Path(image_path).name in example_image_names:
                    key = (Path(image_path).name, beta)
                    examples.setdefault(key, {})["original_rgb"] = row["original_rgb"]
                    examples[key][model_name] = row["recon_rgb"]
                    examples[key][f"{model_name}_metrics"] = {
                        "bpp": row["bpp"],
                        "psnr_rgb": row["psnr_rgb"],
                        "ssim_rgb": row["ssim_rgb"],
                    }
    finally:
        del net
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return pd.DataFrame(rows), examples


def run_shared_comparison(
    baseline_checkpoint: str | Path,
    finetuned_checkpoint: str | Path,
    data_dir: str | Path,
    betas: list[str] | None = None,
    baseline_betas: list[str] | None = None,
    finetuned_betas: list[str] | None = None,
    max_images: int | None = 12,
    num_example_images: int = 3,
    image_glob: str = "*.png",
) -> tuple[pd.DataFrame, dict]:
    betas = betas or list(DEFAULT_BETAS)
    baseline_betas = baseline_betas or betas
    finetuned_betas = finetuned_betas or betas
    image_paths = list_dataset_images(data_dir, image_glob=image_glob)
    if max_images is not None and max_images > 0:
        image_paths = image_paths[:max_images]
    example_image_names = [p.name for p in image_paths[:num_example_images]]

    baseline_df, baseline_examples = evaluate_checkpoint(
        baseline_checkpoint,
        "original_shared",
        image_paths,
        betas=baseline_betas,
        example_image_names=example_image_names,
    )
    finetuned_df, finetuned_examples = evaluate_checkpoint(
        finetuned_checkpoint,
        "finetuned_shared",
        image_paths,
        betas=finetuned_betas,
        example_image_names=example_image_names,
    )

    merged_examples = dict(baseline_examples)
    for key, value in finetuned_examples.items():
        merged_examples.setdefault(key, {}).update(value)

    df = pd.concat([baseline_df, finetuned_df], ignore_index=True)
    return df, merged_examples


def summarize_curves(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["model", "beta"]
    if "target_rate_point" in df.columns:
        group_cols = ["model", "target_rate_point", "beta"]
        if "anchor" in df.columns:
            group_cols.append("anchor")

    summary = (
        df.groupby(group_cols, as_index=False)
        .agg(
            images=("image_name", "count"),
            bpp=("bpp", "mean"),
            psnr_rgb=("psnr_rgb", "mean"),
            ssim_rgb=("ssim_rgb", "mean"),
            psnr_y=("psnr_y", "mean"),
            psnr_u=("psnr_u", "mean"),
            psnr_v=("psnr_v", "mean"),
        )
        .sort_values(["model", "bpp"])
    )
    return summary


def _interp_sorted(x: np.ndarray, y: np.ndarray, target: float) -> float:
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    unique_x, unique_idx = np.unique(x, return_index=True)
    unique_y = y[unique_idx]
    return float(np.interp(target, unique_x, unique_y))


def rate_match_summary(
    df: pd.DataFrame,
    target_bpps: list[float] | None = None,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Summarize each model at target bpp values using curve interpolation.

    The input rows are per-image/per-beta measurements. We first average them into
    one RD curve per model, then interpolate metric values at the requested bpps.
    If a target is outside a model's measured range, interpolated metrics are left
    blank and the nearest measured point is still reported for context.
    """
    target_bpps = target_bpps or list(DEFAULT_TARGET_BPPS)
    metrics = metrics or list(METRIC_COLUMNS)
    curve_df = summarize_curves(df)
    rows = []

    for model, model_df in curve_df.groupby("model", sort=False):
        model_df = model_df.sort_values("bpp").reset_index(drop=True)
        bpps = model_df["bpp"].to_numpy(dtype=float)
        if len(bpps) == 0:
            continue
        bpp_min = float(bpps.min())
        bpp_max = float(bpps.max())

        for target_bpp in target_bpps:
            nearest_idx = int(np.argmin(np.abs(bpps - target_bpp)))
            nearest = model_df.iloc[nearest_idx]
            in_range = bpp_min <= target_bpp <= bpp_max and len(np.unique(bpps)) >= 2
            row = {
                "model": model,
                "target_bpp": float(target_bpp),
                "in_range": bool(in_range),
                "bpp_min": bpp_min,
                "bpp_max": bpp_max,
                "nearest_beta": float(nearest["beta"]),
                "nearest_bpp": float(nearest["bpp"]),
                "nearest_bpp_error": float(nearest["bpp"] - target_bpp),
            }
            for metric in metrics:
                row[f"{metric}_interp"] = (
                    _interp_sorted(bpps, model_df[metric].to_numpy(dtype=float), target_bpp)
                    if in_range
                    else np.nan
                )
                row[f"{metric}_nearest"] = float(nearest[metric])
            rows.append(row)
    return pd.DataFrame(rows)


def rate_match_deltas(
    target_df: pd.DataFrame,
    baseline_model: str = "original_shared",
    candidate_model: str = "finetuned_shared",
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    metrics = metrics or list(METRIC_COLUMNS)
    baseline = target_df[target_df["model"] == baseline_model].set_index("target_bpp")
    candidate = target_df[target_df["model"] == candidate_model].set_index("target_bpp")
    rows = []
    for target_bpp in sorted(set(baseline.index).intersection(candidate.index)):
        b_row = baseline.loc[target_bpp]
        c_row = candidate.loc[target_bpp]
        row = {
            "target_bpp": float(target_bpp),
            "baseline_model": baseline_model,
            "candidate_model": candidate_model,
            "both_in_range": bool(b_row["in_range"] and c_row["in_range"]),
            "baseline_nearest_bpp": float(b_row["nearest_bpp"]),
            "candidate_nearest_bpp": float(c_row["nearest_bpp"]),
        }
        for metric in metrics:
            b_val = b_row[f"{metric}_interp"]
            c_val = c_row[f"{metric}_interp"]
            row[f"{metric}_delta_interp"] = float(c_val - b_val) if pd.notna(b_val) and pd.notna(c_val) else np.nan
            row[f"{metric}_delta_nearest"] = float(c_row[f"{metric}_nearest"] - b_row[f"{metric}_nearest"])
        rows.append(row)
    return pd.DataFrame(rows)


def save_rate_match_outputs(
    df: pd.DataFrame,
    examples: dict,
    output_dir: str | Path,
    target_bpps: list[float] | None = None,
    baseline_model: str = "original_shared",
    candidate_model: str = "finetuned_shared",
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if examples:
        save_results(df, examples, output_dir)
    else:
        df.to_csv(output_dir / "metrics.csv", index=False)
    curve_df = summarize_curves(df)
    target_df = rate_match_summary(df, target_bpps=target_bpps)
    delta_df = rate_match_deltas(
        target_df,
        baseline_model=baseline_model,
        candidate_model=candidate_model,
    )

    curve_path = output_dir / "curve_summary.csv"
    target_path = output_dir / "target_summary.csv"
    delta_path = output_dir / "target_deltas.csv"
    curve_df.to_csv(curve_path, index=False)
    target_df.to_csv(target_path, index=False)
    delta_df.to_csv(delta_path, index=False)
    return {
        "metrics": output_dir / "metrics.csv",
        "curve_summary": curve_path,
        "target_summary": target_path,
        "target_deltas": delta_path,
        "examples": output_dir / "examples.json",
    }


def save_results(df: pd.DataFrame, examples: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "metrics.csv", index=False)

    example_manifest = {}
    for (image_name, beta), payload in examples.items():
        key = f"{Path(image_name).stem}_beta_{str(beta).replace('.', '_')}"
        original = payload.get("original_rgb")
        if original is not None:
            Image.fromarray(original).save(output_dir / f"{key}_original.png")
        for model_name in ["original_shared", "finetuned_shared"]:
            recon = payload.get(model_name)
            metrics = payload.get(f"{model_name}_metrics")
            if recon is not None:
                Image.fromarray(recon).save(output_dir / f"{key}_{model_name}.png")
            if metrics is not None:
                example_manifest.setdefault(key, {})[model_name] = metrics
    (output_dir / "examples.json").write_text(json.dumps(example_manifest, indent=2) + "\n")
