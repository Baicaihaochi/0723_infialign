#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-${PWD}/verl_data}"
RAW_DIR="${DATA_DIR}/raw"

DAPO_REVISION="65877096c24ffa7abc4e4fa5edb95cf3413a5674"
AIME_REVISION="aa49075e24ad594b79fdf0bdcefa735c2181be67"
DAPO_SHA256="534375d6bb8630d22ab46a56e11f2ffec1d288d8f7d04099bc82d68948705941"
AIME_SHA256="12154e38a716d12db5731f9a022ae69a610c4f7d0e0dcc04e902887a686877e7"

DAPO_RAW="${RAW_DIR}/dapo-math-17k.parquet"
AIME_RAW="${RAW_DIR}/aime-2024.parquet"
TRAIN_OUTPUT="${TRAIN_OUTPUT:-${DATA_DIR}/dapo-math-17k-cs.parquet}"
VAL_OUTPUT="${VAL_OUTPUT:-${DATA_DIR}/aime-2024-cs.parquet}"
DATA_MANIFEST="${DATA_MANIFEST:-${DATA_DIR}/data_manifest.json}"

mkdir -p "${RAW_DIR}" "$(dirname "${TRAIN_OUTPUT}")" "$(dirname "${VAL_OUTPUT}")"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

download_checked() {
  local url="$1"
  local destination="$2"
  local expected="$3"
  if [[ -f "${destination}" ]] && [[ "$(sha256_file "${destination}")" == "${expected}" ]]; then
    return
  fi
  local temporary="${destination}.partial"
  rm -f "${temporary}"
  curl --fail --location --retry 5 --retry-all-errors --output "${temporary}" "${url}"
  local observed
  observed="$(sha256_file "${temporary}")"
  if [[ "${observed}" != "${expected}" ]]; then
    rm -f "${temporary}"
    echo "Checksum mismatch for ${destination}: expected ${expected}, got ${observed}" >&2
    exit 1
  fi
  mv "${temporary}" "${destination}"
}

download_checked \
  "https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k/resolve/${DAPO_REVISION}/data/dapo-math-17k.parquet?download=true" \
  "${DAPO_RAW}" \
  "${DAPO_SHA256}"
download_checked \
  "https://huggingface.co/datasets/BytedTsinghua-SIA/AIME-2024/resolve/${AIME_REVISION}/data/aime-2024.parquet?download=true" \
  "${AIME_RAW}" \
  "${AIME_SHA256}"

python3 "${SCRIPT_DIR}/prepare_data.py" \
  --train-input "${DAPO_RAW}" \
  --val-input "${AIME_RAW}" \
  --train-output "${TRAIN_OUTPUT}" \
  --val-output "${VAL_OUTPUT}" \
  --manifest "${DATA_MANIFEST}"

echo "TRAIN_FILE=${TRAIN_OUTPUT}"
echo "VAL_FILE=${VAL_OUTPUT}"
echo "DATA_MANIFEST=${DATA_MANIFEST}"

