#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="${JPEG_AI_VENV:-.venv}"
PYTHON_BIN="${PYTHON:-python3}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

apt_install() {
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "apt-get not found; skipping system package install"
    return
  fi
  if [[ "$(id -u)" -eq 0 ]]; then
    apt-get update
    apt-get install -y --no-install-recommends "$@"
  else
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends "$@"
  fi
}

if [[ "${JPEG_AI_SKIP_APT:-0}" == "1" ]]; then
  echo "[jpeg-ai] Skipping Ubuntu package install because JPEG_AI_SKIP_APT=1"
else
  echo "[jpeg-ai] Installing Ubuntu packages..."
  apt_install   build-essential   ca-certificates   curl   ffmpeg   g++   git   libglib2.0-0   libsm6   libxext6   libxrender1   make   python3-dev   python3-venv   unzip   wget
fi


if ! command -v nvidia-smi >/dev/null 2>&1; then
  cat <<'EOF'
[jpeg-ai] WARNING: nvidia-smi was not found.
The GPU installer can install CUDA-enabled PyTorch wheels, but it cannot install
or fix the system NVIDIA driver. Install a driver first if torch.cuda is not
visible after this script finishes.
EOF
else
  nvidia-smi || true
fi

echo "[jpeg-ai] Creating Python environment at ${VENV_DIR}..."
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel

echo "[jpeg-ai] Installing CUDA PyTorch from ${PYTORCH_INDEX_URL}..."
python -m pip install torch torchvision --index-url "${PYTORCH_INDEX_URL}"

echo "[jpeg-ai] Installing JPEG AI Python dependencies..."
python -m pip install -r ubuntu/requirements-base.txt

echo "[jpeg-ai] Downloading official inference models..."
bash ubuntu/download_official_models.sh

echo "[jpeg-ai] Building native entropy-coding extensions..."
python scripts/build_native_extensions.py

echo "[jpeg-ai] Running install check..."
python scripts/check_install.py --mode gpu

cat <<'EOF'

[jpeg-ai] GPU install complete.
Next:
  source .venv/bin/activate
  ./jpegai check --strict
  ./jpegai eval examples/cellpose/test --image-glob "*_img.png" --rates 12 25 50 --out results/cellpose_smoke --overwrite
EOF
