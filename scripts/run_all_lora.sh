#!/bin/bash
set -e

cd "$(dirname "$0")/.."

TASKS=(
  "eng laptop"
  "eng restaurant"
  "zho laptop"
  "zho restaurant"
  "jpn hotel"
  "rus restaurant"
  "tat restaurant"
  "ukr restaurant"
)

for TASK in "${TASKS[@]}"; do
  read LANG DOMAIN <<< "$TASK"

  echo "🚀 Training: $LANG / $DOMAIN"

  export LANG_CODE="$LANG"
  export TRAIN_FILE="data/train/${LANG}_${DOMAIN}_train.jsonl"
  export OUTPUT_DIR="outputs/model/qwen14b_${LANG}_${DOMAIN}"

  python src/train_lora.py
done