#!/bin/bash
# Stage 15 holdout data on the HPC: EDGAR index -> text (+ prices in parallel) -> FinBERT (GPU $CARD) -> events.
# Waits for GPU $CARD to be idle (default 1), runs niced, never touches other users' jobs.
# GPU_WAIT=0 skips the idle wait (share a card with our own job); SKIP_FILINGS=1 starts at text/prices.
#
# Launch on waam-hpc from the run's clone:
#   nohup env CARD=1 ./scripts/hpc_queue_stage15.sh > logs/queue_stage15.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
CARD=${CARD:-1}
MEM_MAX=${MEM_MAX:-1024}
UTIL_MAX=${UTIL_MAX:-10}
GPU_WAIT=${GPU_WAIT:-1}
SKIP_FILINGS=${SKIP_FILINGS:-0}
LOG=state/experiments/stage15/logs
mkdir -p "$LOG" logs
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=$CARD
PY=${PY:-$HOME/Downloads/Kronos/.venv/bin/python}
# SEC fair-access user agent from the main checkout's .env (the clone has none)
export SEC_USER_AGENT="${SEC_USER_AGENT:-$(grep '^SEC_USER_AGENT=' "$HOME/Downloads/Kronos/.env" | cut -d= -f2- | tr -d '"')}"

wait_gpu() {
  until read -r mem util < <(nvidia-smi -i "$CARD" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ","); \
        [ "$mem" -lt "$MEM_MAX" ] && [ "$util" -lt "$UTIL_MAX" ]; do
    echo "$(date +%T) card $CARD busy (mem $mem MiB, util $util %), waiting"; sleep 120
  done
}

run() {  # name, gpu(0/1), module arguments
  local name=$1 gpu=$2; shift 2
  [ "$gpu" = 1 ] && [ "$GPU_WAIT" = 1 ] && wait_gpu
  echo "$(date -Is) start $name"
  nice -n 10 "$PY" -m "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "$(date -Is) end $name exit=$rc"
  return $rc
}

[ "$SKIP_FILINGS" = 1 ] || run filings 0 research.stage15 filings || exit 1
run prices 0 research.stage15 prices &
PRICES_PID=$!
run text 0 research.stage15 text || exit 1
run score 1 research.stage15 score || exit 1
wait $PRICES_PID || exit 1
run events 0 research.stage15 events || exit 1
echo "$(date -Is) all done"
