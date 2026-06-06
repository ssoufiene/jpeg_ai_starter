# Modifications From The Upstream JPEG AI Reference Software

This repo keeps the JPEG AI reference structure, but packages the patched version
we used for modern Ubuntu machines. The goal is to preserve reference behavior
while making installation, inference, RD evaluation, and small fine-tuning runs
repeatable.

## Ubuntu Packaging

- Added `ubuntu/install_cpu.sh` for CPU-only setups.
- Added `ubuntu/install_gpu.sh` for NVIDIA GPU setups.
- Added `ubuntu/requirements-base.txt` with modern dependency ranges and no old
  Python 3.7 / Torch 1.10 / NumPy 1.19 pins.
- Added `ubuntu/download_official_models.sh` so installers fetch the official
  inference weights and training-stage checkpoints from plain HTTPS archives by
  default.
- Added `JPEG_AI_MODELS_URL`, `JPEG_AI_TRAINING_MODELS_URL`, and checksum
  overrides for mirrors on GitHub Releases, Hugging Face, Google Drive, or
  internal storage.
- Added `scripts/package_official_models.py` to build those archives from a
  local official model folder.
- Added `scripts/check_install.py` to verify Python imports, torch/CUDA state,
  native entropy extensions, and model directory layout.
- Added the `./jpegai` wrapper command for common workflows.
- Added three small Cellpose example images under `examples/cellpose/test/` for
  real-image smoke tests.

## Native Extension Build

- Added `scripts/build_native_extensions.py`.
- It builds the pybind11 entropy-coding extensions with the active Python
  interpreter, avoiding brittle hard-coded upstream environment assumptions.

## Modern GPU Compatibility

- Replaced problematic `torch.erfc(...)` use in probability models with equivalent
  `torch.erf(...)` expressions. This avoids CUDA/NVRTC builtin failures seen on
  newer GPU stacks while preserving the Gaussian CDF computation.

## Optional Import Hardening

Some upstream tools imported optional dependencies even when unused. We made
basic encode/decode/eval imports more forgiving:

- profiler imports can be absent without breaking basic imports
- GPU memory profiler is optional
- ICCI/eICCI filter imports are optional
- RDLR import is optional
- training utility import of `train` is guarded

## Training/Fine-Tuning Usability

- Included the full generic training source needed by fine-tuning helpers.
- Added `scripts/fine_tune_dataset.py` for single-machine fine-tuning on any image
  folder.
- Updated `scripts/fine_tune_jpeg_ai_anchors.py` to launch the generic fine-tune
  script once per anchor.
- Added heartbeat JSON, validation JSON, tqdm progress, and configurable workers.
- Default fine-tune recipe freezes analysis, entropy, and gain/rate-control parts
  for a more rate-stable first experiment.
- Fixed criterion device selection so CPU fine-tune smoke runs do not try to
  move losses to a missing CUDA device.

## Evaluation Helpers

- Added scripts for actual bitstream RD evaluation and rate matching:
  - `scripts/evaluate_jpeg_ai_anchor_rd.py`
  - `scripts/shared_rd_eval.py`
  - `scripts/rate_match_jpeg_ai_shared.py`
- These scripts parse actual `.bits` sizes and write CSV summaries for plotting.

## What Is Not Included

- Large official model checkpoints are not committed; installers download the
  release archives instead.
- Full datasets and result artifacts are not committed.
- Notebook-first packaging is not the primary path; this repo is Ubuntu-first.
