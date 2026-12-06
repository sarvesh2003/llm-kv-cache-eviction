#!/usr/bin/env bash
# Laptop-side replacement for autosave.sh (owner: Prakash). Runs ON THE LAPTOP (Git Bash).
#
#   bash pod/sync_results.sh HOST PORT [RUN] [MINUTES]
#
# Every MINUTES (default 20) copies the small result files of the pod's run into
# results/llama31-8b/RUN/ and commits them; set PUSH=1 to also push. When the pod's collect.sh
# has finished (MAIN_DONE), it downloads the bundle, verifies SHA256SUMS, extracts it here
# (tensors stay out of git), commits, and exits. It never stops the pod.
set -uo pipefail
HOST=$1; PORT=$2; RUN=${3:-main}; EVERY=${4:-20}
M=llama31-8b
D=results/$M/$RUN
KEY=${KEY:-$HOME/.ssh/id_ed25519}
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -p $PORT -i $KEY root@$HOST"
SCP="scp -q -P $PORT -i $KEY"
mkdir -p "$D"

commit() {
  git add "$D" ':!'"$D/tensors" 2>/dev/null
  git commit -qm "$1" && echo "committed: $1" || echo "nothing new ($(date +%H:%M))"
  [ -n "${PUSH:-}" ] && git push -q && echo "pushed"
}

while true; do
  for f in raw.jsonl progress.csv errors.jsonl manifest.json gpu_log.csv; do
    $SCP "root@$HOST:/workspace/results/$M/$RUN/$f" "$D/" 2>/dev/null
  done
  n=$( [ -f "$D/raw.jsonl" ] && wc -l < "$D/raw.jsonl" || echo 0 )
  echo "$(date +%H:%M) rows: $n (questions ~ $((n / 14)))"
  commit "autosave $M $RUN $(date -u +%H:%M) ($n rows)"

  if $SSH "grep -q MAIN_DONE /workspace/logs/collect-$RUN.log" 2>/dev/null; then
    B=$($SSH "ls -t /workspace/bundle_${M}_${RUN}_*.tar.gz | head -1")
    echo "run finished; downloading $B"
    T=$(mktemp -d)
    $SCP "root@$HOST:$B" "$T/" || { echo "bundle download failed"; exit 1; }
    tar -xzf "$T/$(basename "$B")" -C "$T"
    (cd "$T/$D" && sha256sum -c --quiet SHA256SUMS) || { echo "SHA256SUMS FAILED: do not stop the pod"; exit 1; }
    echo "bundle verified"
    cp -r "$T/$D/." "$D/"
    cp "$T/$(basename "$B")" "results/$M/" && echo "bundle kept at results/$M/$(basename "$B") (not committed)"
    commit "results: $M $RUN (bundle verified)"
    echo "DONE: safe to stop the pod."
    exit 0
  fi
  sleep $((EVERY * 60))
done
