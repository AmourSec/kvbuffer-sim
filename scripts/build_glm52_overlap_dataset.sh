#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    PYTHON="${ROOT_DIR}/.venv/bin/python"
  else
    PYTHON="python3.12"
  fi
elif [[ "${PYTHON}" != /* && "${PYTHON}" == */* ]]; then
  PYTHON="${ROOT_DIR}/${PYTHON#./}"
fi

SOURCE_DIR="${SOURCE_DIR:-${ROOT_DIR}/data/sources/glm52-dialogue}"
OUTPUT="${OUTPUT:-${ROOT_DIR}/datasets/glm52-128k-overlap}"
OFFLINE="${OFFLINE:-0}"
FORCE="${FORCE:-0}"

if [[ "${OFFLINE}" != "0" && "${OFFLINE}" != "1" ]]; then
  echo "OFFLINE must be 0 or 1" >&2
  exit 2
fi
if [[ "${FORCE}" != "0" && "${FORCE}" != "1" ]]; then
  echo "FORCE must be 0 or 1" >&2
  exit 2
fi
if [[ "${OFFLINE}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
fi

"${PYTHON}" "${SCRIPT_DIR}/check_glm52_build_env.py"
if [[ "${OFFLINE}" == "1" ]]; then
  if [[ ! -f "${SOURCE_DIR}/sources.json" ]]; then
    echo "offline source manifest is missing: ${SOURCE_DIR}/sources.json" >&2
    exit 2
  fi
else
  "${PYTHON}" "${SCRIPT_DIR}/download_glm52_sources.py" --output-dir "${SOURCE_DIR}"
fi

generate_args=(
  "${SCRIPT_DIR}/generate_glm52_dataset.py"
  --source-dir "${SOURCE_DIR}"
  --output "${OUTPUT}"
)
if [[ "${FORCE}" == "1" ]]; then
  generate_args+=(--force)
fi
"${PYTHON}" "${generate_args[@]}"
"${PYTHON}" "${SCRIPT_DIR}/validate_dataset.py" --dataset "${OUTPUT}"
