#!/usr/bin/env python3
import argparse
import ctypes
import json
import os
import random
import socket
import sys
import time
from pathlib import Path


def _candidate_cuda_lib_dirs() -> list[str]:
    pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_packages = Path(sys.executable).resolve().parents[1] / "lib" / pyver / "site-packages"
    candidate_dirs = []
    nvidia_root = site_packages / "nvidia"
    if nvidia_root.exists():
        for lib_dir in nvidia_root.glob("*/lib"):
            candidate_dirs.append(str(lib_dir))
    return candidate_dirs


def _extend_ld_library_path() -> None:
    candidate_dirs = _candidate_cuda_lib_dirs()
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    merged = [p for p in candidate_dirs if p]
    if existing:
        merged.append(existing)
    os.environ["LD_LIBRARY_PATH"] = ":".join(merged)
    preload_names = [
        "libnvrtc.so.13",
        "libnvrtc-builtins.so.13.0",
    ]
    for lib_dir in candidate_dirs:
        for lib_name in preload_names:
            lib_path = Path(lib_dir) / lib_name
            if lib_path.exists():
                try:
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def _reexec_with_cuda_libs() -> None:
    if os.environ.get("JPEG_AI_QWEN_REEXEC") == "1":
        return
    candidate_dirs = _candidate_cuda_lib_dirs()
    if not candidate_dirs:
        return
    env = os.environ.copy()
    existing = env.get("LD_LIBRARY_PATH", "")
    merged = [p for p in candidate_dirs if p]
    if existing:
        merged.append(existing)
    env["LD_LIBRARY_PATH"] = ":".join(merged)
    env["JPEG_AI_QWEN_REEXEC"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)


_reexec_with_cuda_libs()
_extend_ld_library_path()

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.train.CCS.acc_train.dataset import CodecDataset, CustomCrop, CustomResize, CustomToTensor
from src.train.CCS.acc_train.graph_utils.loss import set_criterion
from src.train.CCS.acc_train.model import Net
from src.train.CCS.acc_train.utils.get_args import get_args
from src.train.CCS.acc_train.utils.mp_env import set_random


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def init_single_process_dist(force_cpu: bool = False) -> None:
    if dist.is_initialized():
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(find_free_port()))
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    backend = "gloo" if force_cpu or not torch.cuda.is_available() else "nccl"
    dist.init_process_group(backend=backend)
    if not force_cpu and torch.cuda.is_available():
        torch.cuda.set_device(0)


def parse_cli():
    parser = argparse.ArgumentParser(
        description=(
            "Single-machine JPEG AI fine-tuning for any image folder. "
            "The script trains a shared variable-rate model over the requested "
            "JPEG AI anchor betas and writes heartbeat/validation JSON files."
        )
    )
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "data" / "train"),
        help="Folder containing training images. Paths written to list files are relative to this folder.",
    )
    parser.add_argument(
        "--image-glob",
        nargs="+",
        default=["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"],
        help="One or more glob patterns, relative to --data-dir.",
    )
    parser.add_argument(
        "--exclude-glob",
        nargs="*",
        default=["*_masks.png", "*_mask.png", "*mask*.png"],
        help="Optional glob patterns to exclude from the training image list.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "train_results_dataset"),
    )
    parser.add_argument(
        "--resume-root",
        default=str(REPO_ROOT / "models" / "VM_common" / "train_stages" / "MSE_VariableRate_12"),
    )
    parser.add_argument("--betas", nargs="+", default=["0.002", "0.012", "0.075", "0.5"])
    parser.add_argument("--resume-beta", default=None, help="Checkpoint beta to initialize the shared model from")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--val-count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU mode. Useful only for install smoke tests.")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--beta-list", default=None, help="Override model beta list for current run")
    parser.add_argument("--frozen-part", nargs="*", default=["analysis", "entropy", "gain_unit"])
    parser.add_argument("--crop-size", type=int, default=320)
    parser.add_argument("--crop-number", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--max-train-steps", type=int, default=0, help="0 means full epoch")
    return parser.parse_args()


def collect_images(data_dir: Path, image_globs: list[str], exclude_globs: list[str]) -> list[str]:
    excluded = set()
    for pattern in exclude_globs:
        excluded.update(path.resolve() for path in data_dir.glob(pattern))

    images = []
    seen = set()
    for pattern in image_globs:
        for path in sorted(data_dir.glob(pattern)):
            if not path.is_file():
                continue
            resolved = path.resolve()
            if resolved in excluded or resolved in seen:
                continue
            seen.add(resolved)
            images.append(path.relative_to(data_dir).as_posix())
    if not images:
        raise FileNotFoundError(
            f"No training images found in {data_dir} with patterns {image_globs}"
        )
    return images


def split_train_val(images: list[str], val_count: int) -> tuple[list[str], list[str]]:
    if len(images) == 1:
        return images, images
    val_count = max(1, min(val_count, len(images) - 1))
    return images[val_count:], images[:val_count]


def create_data_loader(data_dir: Path, names: list[str], batch_size: int, workers: int, train: bool, crop_size: int, crop_number: int):
    list_path = data_dir / ("_jpegai_train_list.txt" if train else "_jpegai_val_list.txt")
    list_path.write_text("\n".join(names) + "\n")
    if train:
        class _TrainTransform:
            def __call__(self, image):
                image = CustomResize([1024, 512])(image)
                image = CustomCrop(crop_size, crop_number)(image)
                return torch.stack([CustomToTensor()(crop) for crop in image])
        transform = _TrainTransform()
    else:
        transform = CustomToTensor()
    dataset = CodecDataset(str(data_dir), str(list_path), transform)
    return DataLoader(
        dataset,
        batch_size=batch_size if train else 1,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_train_args(beta: str, cli_args, train_url: Path):
    args = get_args([])
    args.local_rank = 0
    args.data_dir = cli_args.data_dir
    args.val_data_dir = cli_args.data_dir
    args.train_url = str(train_url)
    args.batch_size = cli_args.batch_size
    args.workers = cli_args.workers
    args.epochs = cli_args.epochs
    args.lr = cli_args.lr
    args.wd = cli_args.weight_decay
    args.seed = cli_args.seed
    args.amp = cli_args.amp
    args.only_cpu = cli_args.cpu
    args.crop_size = cli_args.crop_size
    args.crop_number = cli_args.crop_number
    args.beta = float(beta)
    args.beta_list = cli_args.beta_list or ",".join(cli_args.betas)
    args.loss_type = "mse"
    args.use_automatic_testing = False
    args.use_automatic_testing_best = False
    args.generate_test_summary = False
    args.frozen_part = cli_args.frozen_part
    args.print_freq = 5
    args.save_epoch = cli_args.save_every
    return args


def create_optimizer(args, net: Net):
    analysis_models, synthesis_models, entropy_models, gain_models = net.parameters()
    params = []
    if "gain_unit" not in args.frozen_part:
        params += gain_models
    if "analysis" not in args.frozen_part:
        params += analysis_models
    if "synthesis" not in args.frozen_part:
        params += synthesis_models
    if "entropy" not in args.frozen_part:
        params += entropy_models
    return torch.optim.Adam(params, lr=args.lr, weight_decay=args.wd)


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


def heartbeat(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def to_scalar(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def validate(net: Net, loader: DataLoader, criterion, args, beta_value: float) -> dict:
    net.set_eval_mode()
    losses = []
    rates = []
    with torch.no_grad():
        for _, x in loader:
            ret = net.val_forward_to_loss(x, criterion, beta_value, args, amp=False)
            losses.append(to_scalar(ret["Loss"]))
            rates.append(to_scalar(ret["Rate"]))
    return {
        "loss": sum(losses) / max(1, len(losses)),
        "rate": sum(rates) / max(1, len(rates)),
        "count": len(losses),
    }


def evaluate_all_betas(net: Net, val_loader: DataLoader, criterion, args, betas: list[str]) -> dict:
    per_beta = {}
    for beta in betas:
        metrics = validate(net, val_loader, criterion, args, float(beta))
        per_beta[beta] = metrics
    mean_loss = sum(item["loss"] for item in per_beta.values()) / max(1, len(per_beta))
    mean_rate = sum(item["rate"] for item in per_beta.values()) / max(1, len(per_beta))
    return {
        "betas": per_beta,
        "mean_loss": mean_loss,
        "mean_rate": mean_rate,
    }


def train_shared_model(cli_args, train_names: list[str], val_names: list[str]) -> None:
    run_dir = Path(cli_args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    heartbeat_path = run_dir / "heartbeat.json"

    resume_beta = cli_args.resume_beta or cli_args.betas[0]
    args = make_train_args(resume_beta, cli_args, run_dir)
    set_random(args.seed)

    train_loader = create_data_loader(Path(cli_args.data_dir), train_names, cli_args.batch_size, cli_args.workers, True, cli_args.crop_size, cli_args.crop_number)
    val_loader = create_data_loader(Path(cli_args.data_dir), val_names, 1, max(0, min(1, cli_args.workers)), False, cli_args.crop_size, cli_args.crop_number)

    net = Net(args)
    net.convert_memory_format(choice=args.mem_format)
    resume_path = Path(cli_args.resume_root) / resume_beta / "best.pth"
    if not resume_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for resume beta {resume_beta}: {resume_path}")
    net.resume_weight(str(resume_path), strict=False)
    attach_single_gpu_module_aliases(net)

    optimizer = create_optimizer(args, net)
    scaler = GradScaler(enabled=cli_args.amp)
    criterion = set_criterion(reg_loss_weight=args.l1)
    best_loss = float("inf")

    initial_val = evaluate_all_betas(net, val_loader, criterion, args, cli_args.betas)
    save_json(run_dir / "initial_val.json", initial_val)
    save_json(
        run_dir / "run_config.json",
        {
            "mode": "shared_variable_rate",
            "betas": cli_args.betas,
            "resume_beta": resume_beta,
            "epochs": cli_args.epochs,
            "batch_size": cli_args.batch_size,
            "workers": cli_args.workers,
            "frozen_part": cli_args.frozen_part,
        },
    )
    print(
        f"[shared] init from beta {resume_beta} | "
        f"mean val loss={initial_val['mean_loss']:.4f} rate={initial_val['mean_rate']:.4f}"
    )

    for epoch in range(cli_args.epochs):
        net.set_train_mode()
        progress = tqdm(train_loader, desc=f"shared epoch {epoch + 1}/{cli_args.epochs}", dynamic_ncols=True)
        for step, (_, x) in enumerate(progress):
            beta = cli_args.betas[(epoch * len(train_loader) + step) % len(cli_args.betas)]
            beta_value = float(beta)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=cli_args.amp):
                loss_dict = net.train_forward_to_loss(x, criterion, beta_value, args, amp=cli_args.amp)
                loss = loss_dict["rd_loss"] + loss_dict["reg_loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            for module in net.model_list:
                clip_grad_norm_(module.parameters(), cli_args.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()

            progress.set_postfix(
                beta=beta,
                loss=f"{float(loss.detach().cpu()):.4f}",
                rd=f"{float(loss_dict['rd_loss'].detach().cpu()):.4f}",
                reg=f"{float(loss_dict['reg_loss'].detach().cpu()):.4e}",
                lr=f"{optimizer.param_groups[0]['lr']:.1e}",
            )
            heartbeat(
                heartbeat_path,
                {
                    "mode": "shared_variable_rate",
                    "sampled_beta": beta,
                    "betas": cli_args.betas,
                    "resume_beta": resume_beta,
                    "epoch": epoch + 1,
                    "total_epochs": cli_args.epochs,
                    "step": step + 1,
                    "total_steps": len(train_loader),
                    "loss": float(loss.detach().cpu()),
                    "rd_loss": float(loss_dict["rd_loss"].detach().cpu()),
                    "reg_loss": float(loss_dict["reg_loss"].detach().cpu()),
                    "lr": optimizer.param_groups[0]["lr"],
                    "timestamp": time.time(),
                },
            )
            if cli_args.max_train_steps and (step + 1) >= cli_args.max_train_steps:
                break

        val_metrics = evaluate_all_betas(net, val_loader, criterion, args, cli_args.betas)
        print(
            f"[shared] epoch {epoch + 1}: "
            f"mean val loss={val_metrics['mean_loss']:.4f} rate={val_metrics['mean_rate']:.4f}"
        )
        save_json(run_dir / f"val_epoch_{epoch + 1}.json", val_metrics)
        is_best = val_metrics["mean_loss"] < best_loss
        if is_best:
            best_loss = val_metrics["mean_loss"]
        net.save_model_and_opt(args, epoch, optimizer, best_loss, model_prefix=f"epoch_{epoch + 1}", is_best=is_best)
    net.save_model_and_opt(args, cli_args.epochs - 1, optimizer, best_loss, model_prefix="final_shared", is_best=False)


def main():
    cli_args = parse_cli()
    if cli_args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    init_single_process_dist(force_cpu=cli_args.cpu)
    images = collect_images(Path(cli_args.data_dir), cli_args.image_glob, cli_args.exclude_glob)
    train_names, val_names = split_train_val(images, cli_args.val_count)
    print(f"train images: {len(train_names)} | val images: {len(val_names)}")
    print(f"shared betas: {' '.join(cli_args.betas)}")

    train_shared_model(cli_args, train_names, val_names)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
