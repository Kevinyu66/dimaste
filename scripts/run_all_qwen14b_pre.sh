#!/bin/bash
set -e

cd "$(dirname "$0")/.."

mkdir -p outputs/preds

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

  echo "🔍 Inference: $LANG / $DOMAIN"

  export LANG=$LANG
  export DOMAIN=$DOMAIN

  export INDEX_PATH="outputs/semantic_index/${LANG}_${DOMAIN}.pt"
  export INPUT_JSONL="data/test/${LANG}_${DOMAIN}_test_task2.jsonl"
  export OUTPUT_JSONL="outputs/preds/${LANG}_${DOMAIN}.jsonl"
  export LORA_PATH="outputs/model/qwen14b_${LANG}_${DOMAIN}"

  python src/qwen14b_f_pre_sh.py
done

echo "✅ Done inference"