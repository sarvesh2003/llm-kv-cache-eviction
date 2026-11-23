#!/usr/bin/env bash
# Kavinn's pod, plan B10 step 6: Qwen main run on the frozen engine, then collect, then stop the pod.
# Resumable: rerunning continues from raw.jsonl. Results on the volume (/workspace/kavinn/results).
M=qwen25-7b; K=/workspace/kavinn; W=/root/kvx-engine
export HF_HOME=$K/hf PYTHONUNBUFFERED=1
cd $W && echo "commit $(git rev-parse --short HEAD)  start $(date -u +%T)"
python -m src.run_conditions --model $M --data data/$M/filtered.jsonl --run main 2>&1 | tee -a logs/qwen-main.log
echo "RUN_EXIT=${PIPESTATUS[0]} $(date -u +%T)" | tee -a logs/qwen-main.log
NO_PUSH=1 BUNDLE_DIR=$K scripts/collect.sh $M main 2>&1 | tee -a logs/collect-qwen-main.log
echo "MAIN_DONE $(date -u +%T)" | tee -a logs/collect-qwen-main.log
for i in $(seq 1 45); do [ -f $K/DOWNLOADED ] && break; sleep 60; done     # laptop download + verify, max 45 min
echo "stopping pod $(date -u +%T) (downloaded flag: $([ -f $K/DOWNLOADED ] && echo yes || echo no))" | tee -a $K/logs/stop.log
export $(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(API_KEY|POD_ID)=" | xargs)
runpodctl stop pod "$RUNPOD_POD_ID" >> $K/logs/stop.log 2>&1
