# Ubuntu Setup

Use one of these installers from the repository root:

```bash
bash ubuntu/install_cpu.sh
bash ubuntu/install_gpu.sh
```

Both create `.venv`, install Python packages, build native JPEG AI entropy
extensions, and run `scripts/check_install.py`.

## CPU

Use CPU when you want to verify the repo or run small inference examples on a
machine without an NVIDIA GPU:

```bash
bash ubuntu/install_cpu.sh
source .venv/bin/activate
./jpegai eval examples/cellpose/test --image-glob "*_img.png" --rates 12 --cpu --out results/cpu_smoke --overwrite
```

## GPU

Use GPU for normal inference speed and fine-tuning:

```bash
bash ubuntu/install_gpu.sh
source .venv/bin/activate
./jpegai check --strict
```

`install_gpu.sh` expects the NVIDIA driver to already work. Check this first:

```bash
nvidia-smi
```

Override the PyTorch CUDA wheel index if needed:

```bash
PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash ubuntu/install_gpu.sh
```

If the system packages are already installed and you are running in a non-interactive
shell without `sudo`, skip the apt step:

```bash
JPEG_AI_SKIP_APT=1 bash ubuntu/install_cpu.sh
```

## Official Models

Both installers download official inference checkpoints and training-stage
checkpoints from plain HTTPS archives and extract them into `models/`.

Default inference archive:

```text
https://github.com/ssoufiene/jpeg_ai_starter/releases/download/models/jpeg_ai_official_models.tar.gz
```

Default training checkpoint archive:

```text
https://github.com/ssoufiene/jpeg_ai_starter/releases/download/models/jpeg_ai_training_checkpoints.tar.gz
```

Useful overrides:

```bash
JPEG_AI_SKIP_MODELS=1 bash ubuntu/install_gpu.sh
JPEG_AI_SKIP_TRAINING_MODELS=1 bash ubuntu/install_gpu.sh
JPEG_AI_MODELS_URL=https://your-mirror/jpeg_ai_official_models.tar.gz bash ubuntu/install_gpu.sh
JPEG_AI_TRAINING_MODELS_URL=https://your-mirror/jpeg_ai_training_checkpoints.tar.gz bash ubuntu/install_gpu.sh
```
