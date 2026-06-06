#!/usr/bin/env python3
"""Export a fine-tuned training checkpoint into the JPEG AI reference model layout."""

import argparse
import json
import shutil
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHORS = ["0.002", "0.012", "0.075", "0.5"]
BRANCH_MODEL_DIRS = ["VM_bop", "VM_hop", "VM_sop"]
METADATA_KEYS = {"epoch", "best_loss", "optimizer", "channel_wise_entropy"}
TEMPLATE_FALLBACK_KEYS = {
    "hyper_scale_decoder.conv1.bias",
    "hyper_scale_decoder.pointwise.bias",
}


COMMON_PREFIXES = {
    "Y": [
        ("entropy_Y.", "entropy."),
        ("entropy.", "entropy."),
        ("vr_vec_Y.", "vr_vec."),
        ("hyper_encoder_Y.", "hyper_encoder."),
        ("hyper_decoder_Y.", "hyper_decoder."),
        ("hyper_scale_decoder_Y.", "hyper_scale_decoder."),
        ("hyper_entropy_Y.", "hyper_entropy."),
        ("context_Y.", "context."),
    ],
    "UV": [
        ("entropy_UV.", "entropy."),
        ("entropy.", "entropy."),
        ("vr_vec_UV.", "vr_vec."),
        ("hyper_encoder_UV.", "hyper_encoder."),
        ("hyper_decoder_UV.", "hyper_decoder."),
        ("hyper_scale_decoder_UV.", "hyper_scale_decoder."),
        ("hyper_entropy_UV.", "hyper_entropy."),
    ],
}


BRANCH_SPECS = [
    ("VM_bop", "encoder_Y", "encoder_Y.coders.bop_prim."),
    ("VM_hop", "encoder_Y", "encoder_Y.coders.hop_prim."),
    ("VM_bop", "encoder_UV", "encoder_UV.coders.bop_sec."),
    ("VM_hop", "encoder_UV", "encoder_UV.coders.hop_sec."),
    ("VM_bop", "decoder_Y", "decoder_Y.coders.bop_prim."),
    ("VM_hop", "decoder_Y", "decoder_Y.coders.hop_prim."),
    ("VM_sop", "decoder_Y", "decoder_Y.coders.sop_prim."),
    ("VM_bop", "decoder_UV", "decoder_UV.coders.bop_sec."),
    ("VM_hop", "decoder_UV", "decoder_UV.coders.hop_sec."),
    ("VM_sop", "decoder_UV", "decoder_UV.coders.sop_sec."),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Split a combined Net checkpoint produced by fine_tune_dataset.py "
            "into VM_common/VM_bop/VM_hop/VM_sop files that the reference encoder "
            "can load for actual codestream evaluation."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--beta", required=True, choices=DEFAULT_ANCHORS)
    parser.add_argument("--output-models-dir", required=True)
    parser.add_argument("--source-models-dir", default=str(REPO_ROOT / "models"))
    parser.add_argument(
        "--common-model-name",
        default="VM_common_int",
        help=(
            "Common-model directory to overwrite. The HOP/tools_on reference "
            "pipeline uses VM_common_int by default."
        ),
    )
    parser.add_argument(
        "--no-link-source",
        action="store_true",
        help="Copy source model files instead of symlinking unchanged files.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Fill missing exported keys from the source template instead of failing.",
    )
    return parser.parse_args()


def link_or_copy(src: Path, dst: Path, copy: bool = False) -> None:
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)
        return
    try:
        dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, symlinks=True)
        else:
            shutil.copy2(src, dst)


def prepare_model_root(source_root: Path, output_root: Path, override_model_dirs: list[str], copy: bool) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    for src_child in sorted(source_root.iterdir()):
        dst_child = output_root / src_child.name
        if src_child.name in override_model_dirs:
            dst_child.mkdir(parents=True, exist_ok=True)
            for src_file in sorted(src_child.iterdir()):
                link_or_copy(src_file, dst_child / src_file.name, copy=copy)
        else:
            link_or_copy(src_child, dst_child, copy=copy)


def load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected dict checkpoint, got {type(checkpoint)} from {path}")
    return checkpoint


def mapped_state(source_state: dict, prefix_pairs: list[tuple[str, str]]) -> dict:
    out = {}
    for src_prefix, dst_prefix in prefix_pairs:
        for key, value in source_state.items():
            if key.startswith(src_prefix):
                out.setdefault(dst_prefix + key[len(src_prefix):], value)
    return out


def template_compatible_value(key: str, value, template_value):
    if value is None:
        return template_value, True
    if key.endswith(".is_quantized"):
        return template_value, True
    if not isinstance(value, torch.Tensor) or not isinstance(template_value, torch.Tensor):
        return value, False
    if value.shape != template_value.shape:
        return value, False
    if value.dtype == template_value.dtype:
        return value, False
    if template_value.dtype == torch.bool:
        return template_value, True
    if not torch.is_floating_point(template_value) and torch.is_floating_point(value):
        if template_value.dtype in (torch.int8, torch.int16, torch.int32, torch.int64):
            info = torch.iinfo(template_value.dtype)
            return value.round().clamp(info.min, info.max).to(template_value.dtype), False
        if template_value.dtype in (torch.uint8,):
            info = torch.iinfo(template_value.dtype)
            return value.round().clamp(info.min, info.max).to(template_value.dtype), False
    return value.to(template_value.dtype), False


def save_filtered_state(
    source_state: dict,
    template_path: Path,
    output_path: Path,
    prefix_pairs: list[tuple[str, str]],
    epoch,
    allow_missing: bool,
) -> dict:
    template = load_checkpoint(template_path)
    mapped = mapped_state(source_state, prefix_pairs)
    exported = {}
    missing = []
    filled_from_template = []

    for key, template_value in template.items():
        if key == "epoch":
            exported[key] = epoch
        elif key in METADATA_KEYS:
            if key in source_state:
                exported[key] = source_state[key]
            else:
                exported[key] = template_value
        elif key in mapped:
            exported_value, used_template = template_compatible_value(key, mapped[key], template_value)
            exported[key] = exported_value
            if used_template:
                filled_from_template.append(key)
        else:
            if allow_missing or key in TEMPLATE_FALLBACK_KEYS:
                exported[key] = template_value
                filled_from_template.append(key)
            else:
                missing.append(key)

    if missing and not allow_missing:
        missing_preview = ", ".join(missing[:8])
        raise KeyError(f"{template_path.name}: missing {len(missing)} mapped keys: {missing_preview}")

    if output_path.exists() or output_path.is_symlink():
        output_path.unlink()
    torch.save(exported, output_path)
    return {
        "path": str(output_path),
        "keys": len(exported),
        "missing_from_checkpoint": missing,
        "filled_from_template": filled_from_template,
    }


def export_checkpoint(args) -> dict:
    checkpoint_path = Path(args.checkpoint)
    source_models = Path(args.source_models_dir)
    output_models = Path(args.output_models_dir)
    beta = args.beta

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)
    if not source_models.exists():
        raise FileNotFoundError(source_models)

    override_model_dirs = [args.common_model_name, *BRANCH_MODEL_DIRS]
    prepare_model_root(source_models, output_models, override_model_dirs, copy=args.no_link_source)
    checkpoint = load_checkpoint(checkpoint_path)
    epoch = checkpoint.get("epoch", -1)
    source_state = {k: v for k, v in checkpoint.items() if k != "optimizer"}
    exported = {}

    for component, prefixes in COMMON_PREFIXES.items():
        template_path = source_models / args.common_model_name / f"{component}_{beta}.pth"
        output_path = output_models / args.common_model_name / f"{component}_{beta}.pth"
        exported[f"{args.common_model_name}/{component}_{beta}.pth"] = save_filtered_state(
            source_state,
            template_path,
            output_path,
            prefixes,
            epoch,
            args.allow_missing,
        )

    for model_dir, stem, src_prefix in BRANCH_SPECS:
        filename = f"{stem}_{beta}.pth"
        template_path = source_models / model_dir / filename
        output_path = output_models / model_dir / filename
        exported[f"{model_dir}/{filename}"] = save_filtered_state(
            source_state,
            template_path,
            output_path,
            [(src_prefix, "")],
            epoch,
            args.allow_missing,
        )

    manifest = {
        "checkpoint": str(checkpoint_path),
        "beta": beta,
        "source_models_dir": str(source_models),
        "output_models_dir": str(output_models),
        "common_model_name": args.common_model_name,
        "epoch": epoch,
        "exported": exported,
    }
    manifest_path = output_models / f"export_anchor_{beta}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> int:
    args = parse_args()
    manifest = export_checkpoint(args)
    manifest_path = Path(manifest["output_models_dir"]) / f"export_anchor_{manifest['beta']}.json"
    print(f"Exported beta {manifest['beta']} to {manifest['output_models_dir']}")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
