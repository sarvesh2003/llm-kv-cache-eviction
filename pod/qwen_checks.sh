#!/usr/bin/env bash
# Kavinn's pod, plan B10 steps 4-5: Qwen bf16 bug checks + 20-question pilot on the frozen engine (v1.0-frozen).
# Mirrors Prakash's pod/main_run.sh; everything of mine under /workspace/kavinn.
set -uo pipefail
REPO=https://github.com/sarvesh2003/llm-kv-cache-eviction.git
M=qwen25-7b; K=/workspace/kavinn; W=/root/kvx-engine
export HF_HOME=$K/hf PYTHONUNBUFFERED=1
rm -rf $W && git clone -q $REPO $W && cd $W && git checkout -q v1.0-frozen && echo "commit $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
mkdir -p $K/results $K/logs && rm -rf results logs && ln -s $K/results results && ln -s $K/logs logs
pip install -q --break-system-packages --root-user-action=ignore -r requirements.txt 2>&1 | grep -vi "already satisfied" | tail -2
python -c "import torch, transformers; assert transformers.__version__ == '4.51.3'; print('torch', torch.__version__, '| transformers', transformers.__version__)"
pip freeze > logs/env_qwen.txt
cp /root/kvx/data/$M/filtered.jsonl data/$M/filtered.jsonl
F=data/$M/filtered.jsonl; echo "data: $(wc -l < $F) questions, sha256 $(sha256sum $F | cut -c1-16)"; grep "^path" configs/$M.yaml
echo "== bugcheck start $(date -u +%T)"
python -m src.bugcheck --model $M --data $F --n 30 2>&1 | tee -a logs/qwen-bugcheck.log
echo "== pilot start $(date -u +%T)"
python -m src.run_conditions --model $M --data $F --run pilot --limit 20 2>&1 | tee -a logs/qwen-pilot.log
echo "PILOT_EXIT=${PIPESTATUS[0]}"
NO_PUSH=1 BUNDLE_DIR=$K scripts/collect.sh $M pilot 2>&1 | tee -a logs/collect-qwen-pilot.log
echo "CHECKS_DONE $(date -u +%T)"
