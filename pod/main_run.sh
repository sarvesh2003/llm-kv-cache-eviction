#!/usr/bin/env bash
# Llama main run on Prakash's RunPod pod (owner: Prakash). Runs ON THE POD.
#
#   scp -P PORT pod/main_run.sh root@HOST:/root/ && ssh -p PORT root@HOST 'bash /root/main_run.sh'
#
# Clones the frozen engine (tag v1.0-frozen, else REF), installs the pinned requirements,
# checks the model, config and data, then starts the main run in tmux session "main" and
# runs collect.sh (NO_PUSH: the pod holds no GitHub token; pod/sync_results.sh pulls from the
# laptop). Results live on the network volume (/workspace/results), so they survive a pod stop.
#
# Env: REF (git ref, default v1.0-frozen), RUN (default main), EXTRA (e.g. --no-attn-diag),
#      DATA_SHA (expected sha256 of data/llama31-8b/filtered.jsonl; checked if set), LIMIT.
set -euo pipefail
REPO=https://github.com/sarvesh2003/llm-kv-cache-eviction.git
REF=${REF:-v1.0-frozen}
RUN=${RUN:-main}
M=llama31-8b
export HF_HOME=/workspace/hf
W=/root/kvx                         # code on container disk: the volume refuses chmod, so git can't live there

echo "== code ($REF)"
rm -rf "$W"
git clone -q "$REPO" "$W"
cd "$W"
git checkout -q "$REF" 2>/dev/null || { echo "ref $REF not found; set REF=<branch or tag>"; exit 1; }
echo "commit $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"

echo "== results and logs on the volume"
mkdir -p /workspace/results /workspace/logs
rm -rf results logs && ln -s /workspace/results results && ln -s /workspace/logs logs

echo "== environment"
pip install -q --break-system-packages -r requirements.txt 2>&1 | grep -vi "already satisfied" | tail -2 || true
python -c "import torch, transformers; assert transformers.__version__ == '4.51.3', transformers.__version__; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
pip freeze > "logs/env_$RUN.txt"

echo "== checks"
grep -q "^path: unsloth/Llama-3.1-8B-Instruct" configs/$M.yaml || grep -q "^path: meta-llama/" configs/$M.yaml
python - <<'EOF'
import yaml; c = yaml.safe_load(open("configs/llama31-8b.yaml")); print("config path:", c["path"])
from huggingface_hub import try_to_load_from_cache
assert try_to_load_from_cache(c["path"], "config.json"), f"{c['path']} not in HF_HOME; download it first"
print("model cached: yes")
EOF
F=data/$M/filtered.jsonl
echo "data: $(wc -l < $F) questions, sha256 $(sha256sum $F | cut -c1-16)"
if [ -n "${DATA_SHA:-}" ]; then
  [ "$(sha256sum $F | cut -d' ' -f1)" = "$DATA_SHA" ] || { echo "filtered.jsonl does not match DATA_SHA"; exit 1; }
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "== launch (tmux session 'main')"
LIM=${LIMIT:+--limit $LIMIT}
cat > /root/run_main.sh <<EOF
cd $W
export HF_HOME=/workspace/hf
python -m src.run_conditions --model $M --data $F --run $RUN $LIM ${EXTRA:-} 2>&1 | tee -a logs/llama-$RUN.log
echo "RUN_EXIT=\${PIPESTATUS[0]}" | tee -a logs/llama-$RUN.log
NO_PUSH=1 BUNDLE_DIR=/workspace scripts/collect.sh $M $RUN 2>&1 | tee -a logs/collect-$RUN.log
echo "MAIN_DONE" >> logs/collect-$RUN.log
exec bash
EOF
tmux kill-session -t main 2>/dev/null || true
tmux new-session -d -s main "bash /root/run_main.sh"
sleep 2
tmux ls
echo "Started. Watch: tail -f /workspace/logs/llama-$RUN.log   (resumable: rerun this script, it continues)"
