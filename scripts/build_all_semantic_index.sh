#!/bin/bash
set -e

cd "$(dirname "$0")/.."

mkdir -p outputs/semantic_index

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

  INPUT="data/train/${LANG}_${DOMAIN}_train.jsonl"
  OUTPUT="outputs/semantic_index/${LANG}_${DOMAIN}.pt"

  echo "➡️ $INPUT → $OUTPUT"

  python src/build_semantic_index.py "$INPUT" "$OUTPUT"
done

echo "✅ Done building all indices"