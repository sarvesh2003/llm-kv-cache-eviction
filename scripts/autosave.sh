#!/usr/bin/env bash
M=$1; R=$2; EVERY=${3:-20}; D=results/$M/$R
while sleep $((EVERY * 60)); do
  git pull --rebase -q
  for f in raw.jsonl progress.csv errors.jsonl manifest.json; do [ -f "$D/$f" ] && git add "$D/$f"; done
  git commit -qm "autosave $M $R $(date -u +%H:%M)" && git push -q || echo "autosave: nothing new or push failed $(date)"
done
