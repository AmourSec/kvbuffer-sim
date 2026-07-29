#!/usr/bin/env bash
set -euo pipefail

SOURCE_ID="${SOURCE_ID:-earnest}"
PRESET="${PRESET:-full}"
SOURCE_TEXT="${SOURCE_TEXT:-data/sources/${SOURCE_ID}.txt}"
OUTPUT="${OUTPUT:-datasets/${PRESET}_${SOURCE_ID}}"

case "${SOURCE_ID}" in
  earnest)
    SOURCE_KIND="${SOURCE_KIND:-play}"
    ;;
  pride)
    SOURCE_KIND="${SOURCE_KIND:-paragraphs}"
    ;;
  *)
    SOURCE_KIND="${SOURCE_KIND:-auto}"
    ;;
esac

if [ ! -f "${SOURCE_TEXT}" ]; then
  python scripts/download_public_text.py \
    --source "${SOURCE_ID}" \
    --output "${SOURCE_TEXT}"
fi

python scripts/generate_dataset.py \
  --preset "${PRESET}" \
  --output "${OUTPUT}" \
  --source-text "${SOURCE_TEXT}" \
  --source-kind "${SOURCE_KIND}"
