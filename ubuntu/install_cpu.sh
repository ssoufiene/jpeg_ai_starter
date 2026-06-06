#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="${JPEG_AI_VENV:-.venv}"
PYTHON_BIN="${PYTHON:-python3}"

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


echo "[jpeg-ai] Creating Python environment at ${VENV_DIR}..."
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel

echo "[jpeg-ai] Installing CPU PyTorch..."
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo "[jpeg-ai] Installing JPEG AI Python dependencies..."
python -m pip install -r ubuntu/requirements-base.txt

echo "[jpeg-ai] Downloading official inference models..."
bash ubuntu/download_official_models.sh

echo "[jpeg-ai] Building native entropy-coding extensions..."
python scripts/build_native_extensions.py

echo "[jpeg-ai] Running install check..."
python scripts/check_install.py --mode cpu

cat <<'EOF'

[jpeg-ai] CPU install complete.
Next:
  source .venv/bin/activate
  ./jpegai check
  ./jpegai eval examples/cellpose/test --image-glob "*_img.png" --rates 12 --cpu --out results/cpu_smoke --overwrite
EOF
