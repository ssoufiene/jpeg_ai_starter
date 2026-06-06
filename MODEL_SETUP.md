# Model Setup

JPEG AI needs checkpoint folders to encode, decode, evaluate, and fine-tune
images. The Ubuntu installers download official inference and training-stage
checkpoint archives by default, but this repo still ignores `models/` so weights
are not stored in Git.

## Default: HTTPS Model Archives

By default both Ubuntu installers run:

```bash
bash ubuntu/download_official_models.sh
```

The downloader fetches two archives, verifies their SHA256 checksums, and
extracts the inference model folders plus training-stage checkpoints into
`models/`.

Default inference archive URL:

```text
https://github.com/ssoufiene/jpeg_ai_starter/releases/download/models/jpeg_ai_official_models.tar.gz
```

Default inference archive SHA256:

```text
3a1ce4968d2d8f13d420542d32556cd1844cdc688a7e946c6df5da77a5f1e533
```

Default training checkpoint archive URL:

```text
https://github.com/ssoufiene/jpeg_ai_starter/releases/download/models/jpeg_ai_training_checkpoints.tar.gz
```

Default training checkpoint archive SHA256:

```text
7d19e531dcca346d998a2c1c16d27b8956beea61254973aca643542bd09ea7b3
```

Useful overrides:

```bash
JPEG_AI_SKIP_MODELS=1 bash ubuntu/install_gpu.sh
JPEG_AI_SKIP_TRAINING_MODELS=1 bash ubuntu/install_gpu.sh
JPEG_AI_FORCE_MODEL_DOWNLOAD=1 bash ubuntu/download_official_models.sh
JPEG_AI_MODELS_URL=https://your-mirror/jpeg_ai_official_models.tar.gz bash ubuntu/install_gpu.sh
JPEG_AI_TRAINING_MODELS_URL=https://your-mirror/jpeg_ai_training_checkpoints.tar.gz bash ubuntu/install_gpu.sh
JPEG_AI_MODELS_SHA256=<optional-sha256> bash ubuntu/download_official_models.sh
JPEG_AI_TRAINING_MODELS_SHA256=<optional-sha256> bash ubuntu/download_official_models.sh
```

## Inference Model Layout

Expected layout for encode/decode/evaluation:

```text
models/
  VM_common_int/
    Y_0.002.pth
    UV_0.002.pth
    ...
  VM_hop/
    encoder_Y_0.002.pth
    decoder_Y_0.002.pth
    ...
  VM_sop/
  VM_bop/
  eICCI_bophop_2d020448_20240229/
```

Run:

```bash
./jpegai check
```

to see which folders are present or missing.

## Fine-Tuning Checkpoints

The generic fine-tuning helper initializes from training-stage checkpoints, not
only from the quantized/inference checkpoint layout. The installer places them
here by default, and you can still pass `--resume-root` for another checkpoint
location:

```text
models/VM_common/train_stages/MSE_VariableRate_12/
  0.002/best.pth
  0.012/best.pth
  0.075/best.pth
  0.5/best.pth
```

## Preparing The Archives

Do not push `.pth` files as normal Git files. Build the inference archive from a
local copy of the official model folder:

```bash
python scripts/package_official_models.py \
  --models-dir /path/to/jpeg-ai-reference-software/models \
  --output dist/jpeg_ai_official_models.tar.gz
```

Build the training checkpoint archive from the same source:

```bash
python scripts/package_official_models.py \
  --models-dir /path/to/jpeg-ai-reference-software/models \
  --model-dirs VM_common/train_stages/MSE_VariableRate_12 \
  --output dist/jpeg_ai_training_checkpoints.tar.gz
```

Upload both `.tar.gz` files to the GitHub Release tagged `models`, or host them
on another HTTPS file service and set `JPEG_AI_MODELS_URL` and
`JPEG_AI_TRAINING_MODELS_URL`.

After downloading, the folders above must live directly under `models/`.
