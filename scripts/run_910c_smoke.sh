#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-python}"
DATASET="${DATASET:-${REPO_ROOT}/datasets/glm52-128k-overlap}"
DEVICE="${DEVICE:-npu:0}"
BUFFER_SIZE="${BUFFER_SIZE:-8192}"
POLICY="${POLICY:-lru}"
DTYPE="${DTYPE:-bfloat16}"

if [ ! -f "${DATASET}/manifest.json" ]; then
  echo "formal dataset manifest is missing: ${DATASET}/manifest.json" >&2
  exit 2
fi

if [ ! -f "${DATASET}/kv_cache.bf16" ] && [ -d "${DATASET}/kv_cache.bf16.parts" ]; then
  "${PYTHON}" "${REPO_ROOT}/scripts/materialize_kv_cache.py" \
    --dataset "${DATASET}"
fi

for required_file in \
  corpus.txt \
  text.jsonl \
  tokens.npy \
  token_index.npy \
  kv_cache.bf16 \
  requests.npz \
  overlap_report.json
do
  if [ ! -f "${DATASET}/${required_file}" ]; then
    echo "formal dataset file is missing: ${DATASET}/${required_file}" >&2
    exit 2
  fi
done

"${PYTHON}" "${REPO_ROOT}/scripts/validate_dataset.py" \
  --dataset "${DATASET}"

"${PYTHON}" "${REPO_ROOT}/scripts/check_torch_npu_backend.py" \
  --device "${DEVICE}" \
  --buffer-size 8 \
  --topk 4 \
  --kv-width 16 \
  --dtype "${DTYPE}"

"${PYTHON}" "${REPO_ROOT}/scripts/run_simulation.py" \
  --dataset "${DATASET}" \
  --policy "${POLICY}" \
  --buffer-size "${BUFFER_SIZE}" \
  --backend torch_npu \
  --device "${DEVICE}"
