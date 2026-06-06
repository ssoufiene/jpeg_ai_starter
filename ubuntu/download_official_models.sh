#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DEFAULT_MODELS_URL="https://github.com/ssoufiene/jpeg-ai-starter/releases/download/models/jpeg_ai_official_models.tar.gz"
DEFAULT_MODELS_SHA256="3a1ce4968d2d8f13d420542d32556cd1844cdc688a7e946c6df5da77a5f1e533"
DEFAULT_TRAINING_MODELS_URL="https://github.com/ssoufiene/jpeg-ai-starter/releases/download/models/jpeg_ai_training_checkpoints.tar.gz"
DEFAULT_TRAINING_MODELS_SHA256="7d19e531dcca346d998a2c1c16d27b8956beea61254973aca643542bd09ea7b3"

MODELS_URL="${JPEG_AI_MODELS_URL:-${DEFAULT_MODELS_URL}}"
MODELS_SHA256="${JPEG_AI_MODELS_SHA256:-}"
TRAINING_MODELS_URL="${JPEG_AI_TRAINING_MODELS_URL:-${DEFAULT_TRAINING_MODELS_URL}}"
TRAINING_MODELS_SHA256="${JPEG_AI_TRAINING_MODELS_SHA256:-}"
MODELS_DIR="${JPEG_AI_MODELS_DIR:-models}"
FORCE="${JPEG_AI_FORCE_MODEL_DOWNLOAD:-0}"
SKIP="${JPEG_AI_SKIP_MODELS:-0}"
SKIP_TRAINING="${JPEG_AI_SKIP_TRAINING_MODELS:-0}"

if [[ -z "${MODELS_SHA256}" ]] && [[ "${MODELS_URL}" == "${DEFAULT_MODELS_URL}" ]]; then
  MODELS_SHA256="${DEFAULT_MODELS_SHA256}"
fi
if [[ -z "${TRAINING_MODELS_SHA256}" ]] && [[ "${TRAINING_MODELS_URL}" == "${DEFAULT_TRAINING_MODELS_URL}" ]]; then
  TRAINING_MODELS_SHA256="${DEFAULT_TRAINING_MODELS_SHA256}"
fi

REQUIRED_INFERENCE_DIRS=(
  VM_common_int
  VM_hop
  VM_sop
  VM_bop
  eICCI_bophop_2d020448_20240229
)

TRAINING_ROOT="VM_common/train_stages/MSE_VariableRate_12"
REQUIRED_TRAINING_BETAS=(
  0.002
  0.012
  0.075
  0.5
)

require_cmd() {
  local cmd="$1"
  local hint="$2"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "${cmd} is required. ${hint}" >&2
    exit 1
  fi
}

dir_has_pth() {
  local dir="$1"
  shopt -s nullglob
  local files=("${dir}"/*.pth)
  shopt -u nullglob
  [[ "${#files[@]}" -gt 0 ]]
}

have_inference_models() {
  local missing=0
  for name in "${REQUIRED_INFERENCE_DIRS[@]}"; do
    if [[ ! -d "${MODELS_DIR}/${name}" ]] || ! dir_has_pth "${MODELS_DIR}/${name}"; then
      missing=1
    fi
  done
  [[ "${missing}" -eq 0 ]]
}

have_training_checkpoints() {
  local missing=0
  for beta in "${REQUIRED_TRAINING_BETAS[@]}"; do
    if [[ ! -f "${MODELS_DIR}/${TRAINING_ROOT}/${beta}/best.pth" ]]; then
      missing=1
    fi
  done
  [[ "${missing}" -eq 0 ]]
}

copy_inference_model_dirs() {
  local source_dir="$1"
  mkdir -p "${MODELS_DIR}"

  for name in "${REQUIRED_INFERENCE_DIRS[@]}"; do
    if [[ ! -d "${source_dir}/${name}" ]]; then
      echo "Downloaded archive is missing ${name}. Expected folders directly in archive or under models/." >&2
      exit 1
    fi
    if ! dir_has_pth "${source_dir}/${name}"; then
      echo "Downloaded archive has ${name}, but no .pth files were found inside it." >&2
      exit 1
    fi
    rm -rf "${MODELS_DIR:?}/${name}"
    cp -a "${source_dir}/${name}" "${MODELS_DIR}/${name}"
  done
}

copy_training_checkpoints() {
  local source_dir="$1"
  local source_root="${source_dir}/${TRAINING_ROOT}"
  local target_root="${MODELS_DIR}/${TRAINING_ROOT}"

  if [[ ! -d "${source_root}" ]]; then
    echo "Downloaded training archive is missing ${TRAINING_ROOT}. Expected it directly in archive or under models/." >&2
    exit 1
  fi

  for beta in "${REQUIRED_TRAINING_BETAS[@]}"; do
    if [[ ! -f "${source_root}/${beta}/best.pth" ]]; then
      echo "Downloaded training archive is missing ${TRAINING_ROOT}/${beta}/best.pth." >&2
      exit 1
    fi
  done

  mkdir -p "$(dirname "${target_root}")"
  rm -rf "${target_root}"
  cp -a "${source_root}" "${target_root}"
}

EXTRACTED_SOURCE_DIR=""

download_archive() {
  local label="$1"
  local url="$2"
  local sha256="$3"
  local archive_name="$4"
  local tmp_dir="$5"
  local archive="${tmp_dir}/${archive_name}"
  local extract_dir="${tmp_dir}/${archive_name}.extract"

  mkdir -p "${extract_dir}"

  echo "[jpeg-ai] Downloading ${label}..."
  echo "[jpeg-ai] URL: ${url}"
  curl -L --fail --retry 3 --retry-delay 2 -o "${archive}" "${url}"

  if [[ -n "${sha256}" ]]; then
    echo "${sha256}  ${archive}" | sha256sum -c -
  fi

  case "${url}" in
    *.zip)
      require_cmd unzip "Install unzip or use a .tar.gz model archive."
      unzip -q "${archive}" -d "${extract_dir}"
      ;;
    *)
      tar -xf "${archive}" -C "${extract_dir}"
      ;;
  esac

  EXTRACTED_SOURCE_DIR="${extract_dir}"
  if [[ -d "${extract_dir}/models" ]]; then
    EXTRACTED_SOURCE_DIR="${extract_dir}/models"
  fi
}

if [[ "${SKIP}" == "1" ]]; then
  echo "[jpeg-ai] Skipping official model download because JPEG_AI_SKIP_MODELS=1"
  exit 0
fi

require_cmd curl "Install curl or set JPEG_AI_SKIP_MODELS=1 and place model folders manually."
require_cmd tar "Install tar or use JPEG_AI_SKIP_MODELS=1 and place model folders manually."

tmp_dir="$(mktemp -d)"
trap 'rm -rf "${tmp_dir}"' EXIT

if [[ "${FORCE}" != "1" ]] && have_inference_models; then
  echo "[jpeg-ai] Official inference model folders already exist in ${MODELS_DIR}; skipping inference download."
else
  download_archive "official JPEG AI inference models" "${MODELS_URL}" "${MODELS_SHA256}" "jpeg_ai_official_models.archive" "${tmp_dir}"
  copy_inference_model_dirs "${EXTRACTED_SOURCE_DIR}"
fi

if [[ "${SKIP_TRAINING}" == "1" ]]; then
  echo "[jpeg-ai] Skipping official training checkpoint download because JPEG_AI_SKIP_TRAINING_MODELS=1"
elif [[ "${FORCE}" != "1" ]] && have_training_checkpoints; then
  echo "[jpeg-ai] Official training checkpoints already exist in ${MODELS_DIR}; skipping training download."
else
  download_archive "official JPEG AI training checkpoints" "${TRAINING_MODELS_URL}" "${TRAINING_MODELS_SHA256}" "jpeg_ai_training_checkpoints.archive" "${tmp_dir}"
  copy_training_checkpoints "${EXTRACTED_SOURCE_DIR}"
fi

if have_inference_models; then
  echo "[jpeg-ai] Official inference models installed in ${MODELS_DIR}."
else
  cat >&2 <<EOF
[jpeg-ai] Model download finished, but required inference folders are still missing.
Set JPEG_AI_MODELS_URL to a different HTTPS archive mirror, or set
JPEG_AI_SKIP_MODELS=1 and place the model folders manually.
EOF
  exit 1
fi

if [[ "${SKIP_TRAINING}" == "1" ]]; then
  echo "[jpeg-ai] Training checkpoints were skipped; fine-tuning needs ${MODELS_DIR}/${TRAINING_ROOT}."
elif have_training_checkpoints; then
  echo "[jpeg-ai] Official training checkpoints installed in ${MODELS_DIR}/${TRAINING_ROOT}."
else
  cat >&2 <<EOF
[jpeg-ai] Training checkpoint download finished, but required best.pth files are still missing.
Set JPEG_AI_TRAINING_MODELS_URL to a different HTTPS archive mirror, or set
JPEG_AI_SKIP_TRAINING_MODELS=1 if you only need inference/evaluation.
EOF
  exit 1
fi
