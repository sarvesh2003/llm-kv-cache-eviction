#!/usr/bin/env bash
set -euo pipefail
M=$1; R=$2; D=results/$M/$R; B=${BUNDLE_DIR:-/workspace}
[ -f "$D/raw.jsonl" ] && python -m src.validate_rows "$D" --expect "${EXPECT:-14}"
cp -f logs/*.log "$D"/ 2>/dev/null || true
(cd "$D" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
NAME=bundle_${M}_${R}_$(date -u +%Y%m%dT%H%M%SZ).tar.gz
tar -czf "$B/$NAME" "$D"
if [ -z "${NO_PUSH:-}" ]; then
  git pull --rebase -q && git add "$D" && git commit -qm "results: $M $R" && git push -q
fi
if [ -n "${HF_UPLOAD_REPO:-}" ]; then
  huggingface-cli upload "$HF_UPLOAD_REPO" "$B/$NAME" "$NAME" --repo-type dataset
fi
echo "Bundle: $B/$NAME ($(du -h "$B/$NAME" | cut -f1)). Download and verify it before stopping the pod."
