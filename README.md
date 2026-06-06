# JPEG AI Starter

A practical Ubuntu setup for the JPEG AI reference software.

This repo keeps the reference codec, but adds the things you actually need to use
it without fighting old dependencies: CPU/GPU installers, a small `./jpegai`
command, model downloads, smoke-test images, RD evaluation, and a simple
fine-tuning entry point.

## Quick Install

CPU-only setup:

```bash
git clone https://github.com/ssoufiene/jpeg_ai_starter.git
cd jpeg_ai_starter
bash ubuntu/install_cpu.sh
```

GPU setup:

```bash
git clone https://github.com/ssoufiene/jpeg_ai_starter.git
cd jpeg_ai_starter
bash ubuntu/install_gpu.sh
```

For GPU, `nvidia-smi` should work before you run the installer. The installer
adds CUDA PyTorch wheels, but it does not install your NVIDIA driver.

After installation:

```bash
source .venv/bin/activate
./jpegai check
```

The installer creates `.venv`, installs Python packages, downloads the official
JPEG AI inference and training checkpoints into `models/`, builds the native
entropy-coding extensions, and runs an install check. The model downloads are
large, so the first install can take a bit.

## Try It

Run a tiny evaluation on the included example images:

```bash
./jpegai eval examples/cellpose/test \
  --image-glob "*_img.png" \
  --rates 12 25 50 \
  --out results/cellpose_smoke \
  --overwrite
```

On CPU, use a smaller smoke test:

```bash
./jpegai eval examples/cellpose/test --image-glob "*_img.png" --rates 12 --cpu --out results/cpu_smoke --overwrite
```

## Common Commands

Encode one image:

```bash
./jpegai encode input.png results/input.bits --rate 50 --rec results/input_rec.png
```

Decode one bitstream:

```bash
./jpegai decode results/input.bits results/input_decoded.png
```

Evaluate a folder:

```bash
./jpegai eval data/test --image-glob "*.png" --rates 12 25 50 75 100 --out results/my_eval
```

Compare the official model with a fine-tuned model directory:

```bash
./jpegai eval data/test \
  --image-glob "*.png" \
  --models-dir models \
  --finetuned-models-dir models_my_dataset_anchors \
  --rates 12 25 50 75 100 \
  --out results/my_dataset_anchor_eval
```

## Fine-Tuning

For real fine-tuning, use a GPU. CPU fine-tuning is mainly for smoke tests.

```bash
./jpegai fine-tune data/train \
  --image-glob "*.png" \
  --out train_results/my_dataset_shared \
  --epochs 5 \
  --batch-size 2 \
  --workers 2 \
  --amp
```

By default this starts from the official training checkpoints downloaded during
install and freezes the analysis, entropy, and gain/rate-control parts. That is
the safer first recipe for small dataset adaptation.

For anchor-by-anchor experiments:

```bash
python scripts/fine_tune_jpeg_ai_anchors.py \
  --data-dir data/train \
  --image-glob "*.png" \
  --output-root train_results/my_dataset_anchors \
  --epochs 5 \
  --amp
```

## Test A Fine-Tuned Model

Fine-tuning writes training checkpoints such as `final_shared.pth` and
`model_best.pth`. Before the reference encoder can use them, export the checkpoint
back into the JPEG AI model-folder layout:

```bash
for beta in 0.002 0.012 0.075 0.5; do
  python scripts/export_jpeg_ai_anchor_models.py \
    --checkpoint train_results/my_dataset_shared/final_shared.pth \
    --beta "$beta" \
    --source-models-dir models \
    --output-models-dir models_my_dataset_finetuned \
    --allow-missing
done
```

Then compare the official model with the fine-tuned one:

```bash
./jpegai eval data/test \
  --image-glob "*.png" \
  --models-dir models \
  --finetuned-models-dir models_my_dataset_finetuned \
  --rates 12 25 50 75 100 \
  --out results/my_dataset_finetuned_eval
```

The compressed bitstreams are saved under `results/.../reference_eval/*/bit/`,
and reconstructed PNGs are saved under `results/.../reference_eval/*/rec/`.

## Models

The installers download the official checkpoint archives from the repo release
assets. The weights are not committed to Git.

Useful switches:

```bash
JPEG_AI_SKIP_MODELS=1 bash ubuntu/install_gpu.sh
JPEG_AI_SKIP_TRAINING_MODELS=1 bash ubuntu/install_gpu.sh
JPEG_AI_FORCE_MODEL_DOWNLOAD=1 bash ubuntu/download_official_models.sh
```

Model layout, archive URLs, SHA256 hashes, and mirror instructions are in
[MODEL_SETUP.md](MODEL_SETUP.md).

## What Changed From Upstream

The short version:

- newer Python and PyTorch dependency setup
- CPU and GPU installers
- automatic official model downloads
- native extension build script for the active Python env
- import fixes for optional upstream dependencies
- compatibility fixes for newer Torch/CUDA stacks
- simple commands for encode, decode, eval, and fine-tune

More detail is in [MODIFICATIONS.md](MODIFICATIONS.md).
