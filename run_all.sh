#!/usr/bin/env bash
set -euo pipefail
if [ "${1:-}" = "--local" ]; then
  for pair in "smollm2-360m llama31-8b" "qwen25-05b qwen25-7b"; do
    set -- $pair; M=$1; D=data/$2/candidates.jsonl
    python -m src.bugcheck --model "$M" --data "$D" --n 30 --shortest --strict
    python -m src.bugcheck --model "$M" --data "$D" --n 30 --shortest --strict --dtype float64
    python -m src.bugcheck --model "$M" --data "$D" --n 10 --shortest
    python -m src.run_conditions --model "$M" --data "$D" --run smoke --limit 20
    python -m src.grade --model "$M" --run smoke --data "$D"
    python -m src.error_analysis --model "$M" --run smoke --data "$D" --all
    python -m src.stats --models "$M" --run smoke --all
    python -m src.figures --models "$M" --run smoke
    NO_PUSH=1 BUNDLE_DIR=. scripts/collect.sh "$M" smoke
  done
elif [ "${1:-}" = "--analysis" ]; then
  for M in llama31-8b qwen25-7b; do
    python -m src.grade --model "$M" --run main
    python -m src.error_analysis --model "$M" --run main --data "data/$M/filtered.jsonl"
  done
  python -m src.stats --models llama31-8b qwen25-7b --run main
  python -m src.figures --models llama31-8b qwen25-7b --run main
fi
