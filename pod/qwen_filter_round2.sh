#!/usr/bin/env bash
# B4.5/B6 top-up: candidates rebuilt with --n_train 19938 (first 6,099 unchanged); filter only the new qids.
export HF_HOME=/workspace/kavinn/hf PYTHONUNBUFFERED=1
cd /root/kvx
echo "round 2 start $(date -u +%T)"
python -m src.filter --model qwen25-7b --cands data/qwen25-7b/candidates.jsonl --out data/qwen25-7b/filtered.jsonl --add-round 2>&1 | tee -a logs/qwen_filter_r2.log
rc=${PIPESTATUS[0]}
mkdir -p /workspace/kavinn/qwen25-7b && cp data/qwen25-7b/* logs/qwen_filter*.log /workspace/kavinn/qwen25-7b/
echo "FILTER R2 EXIT: $rc at $(date -u +%T)"
