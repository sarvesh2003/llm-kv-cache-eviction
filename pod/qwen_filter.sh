#!/usr/bin/env bash
# Kavinn's pod session: setup + Qwen filtering (plan B10 steps 1-2).
# Code: Prakash's frozen grader c4d230b, the same way he filtered Llama. Everything of mine lives under /workspace/kavinn.
export HF_HOME=/workspace/kavinn/hf HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
K=/workspace/kavinn; mkdir -p $K/logs $K/hf
pip install -q --break-system-packages --root-user-action=ignore "transformers==4.51.3" "accelerate>=0.33" pyyaml pandas huggingface_hub hf_transfer 2>&1 | tail -3
python -c "import torch, transformers; print('versions', torch.__version__, transformers.__version__)"
pip freeze > $K/logs/env.txt
cd /root && rm -rf kvx && git clone -q https://github.com/sarvesh2003/llm-kv-cache-eviction kvx && cd kvx
git checkout -q --detach c4d230b && echo "code: $(git rev-parse HEAD)"
mkdir -p data/qwen25-7b logs
git show origin/kavinn/qwen-stats-analysis:data/qwen25-7b/candidates.jsonl > data/qwen25-7b/candidates.jsonl
git show origin/kavinn/qwen-stats-analysis:data/qwen25-7b/candidates_stats.json > data/qwen25-7b/candidates_stats.json
echo "candidates: $(wc -l < data/qwen25-7b/candidates.jsonl) lines, sha256 $(sha256sum data/qwen25-7b/candidates.jsonl | cut -c1-16)"
echo "download start $(date -u +%T)"; huggingface-cli download Qwen/Qwen2.5-7B-Instruct 2>&1 | tail -1; echo "download end $(date -u +%T)"
echo "filter start $(date -u +%T)"
python -m src.filter --model qwen25-7b --cands data/qwen25-7b/candidates.jsonl --out data/qwen25-7b/filtered.jsonl 2>&1 | tee -a logs/qwen_filter.log
rc=${PIPESTATUS[0]}
mkdir -p $K/qwen25-7b && cp data/qwen25-7b/* logs/qwen_filter.log $K/qwen25-7b/ && ls -la $K/qwen25-7b
echo "FILTER EXIT: $rc at $(date -u +%T)"
