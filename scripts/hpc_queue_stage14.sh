#!/bin/bash
# Stage 14 on the HPC: arm S signals, fine-tune (arm F) + its signals, then arm B (Kronos-base).
# Waits for GPU $CARD to be idle (default 0), runs niced, never touches other users' jobs.
# Every arm runs on this one GPU, as registered.
#
# Launch on waam-hpc from the run's clone:
#   nohup env CARD=0 ./scripts/hpc_queue_stage14.sh > logs/queue_stage14.out 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
CARD=${CARD:-0}
MEM_MAX=${MEM_MAX:-1024}
UTIL_MAX=${UTIL_MAX:-10}
LOG=state/experiments/stage14/logs
mkdir -p "$LOG" logs
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=$CARD
PY=${PY:-$HOME/Downloads/Kronos/.venv/bin/python}

wait_gpu() {
  until read -r mem util < <(nvidia-smi -i "$CARD" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ","); \
        [ "$mem" -lt "$MEM_MAX" ] && [ "$util" -lt "$UTIL_MAX" ]; do
    echo "$(date +%T) card $CARD busy (mem $mem MiB, util $util %), waiting"; sleep 120
  done
}

step() {  # name, then the python module arguments
  local name=$1; shift
  wait_gpu
  echo "$(date -Is) start $name"
  nice -n 10 "$PY" -m "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "$(date -Is) end $name exit=$rc"
  return $rc
}

# Training data (CPU, network) downloads while arm S uses the GPU
echo "$(date -Is) start data download"
nice -n 10 "$PY" -m research.kronos_finetune data > "$LOG/data.log" 2>&1 &
DATA_PID=$!
step S_sp500   research.stage14 signals S sp500   || exit 1
step S_holdout research.stage14 signals S holdout || exit 1
wait $DATA_PID || { echo "$(date -Is) data download failed"; exit 1; }
echo "$(date -Is) end data download"
step finetune  research.kronos_finetune train     || exit 1
step F_sp500   research.stage14 signals F sp500   || exit 1
step F_holdout research.stage14 signals F holdout || exit 1
step B_sp500   research.stage14 signals B sp500   || exit 1
step B_holdout research.stage14 signals B holdout || exit 1
echo "$(date -Is) stage 14 signals complete"
