#!/bin/bash
# Stage 10 step C: generate holdout (S&P 400/600) Kronos Mondays on the HPC.
# Waits for GPU card $CARD to be idle (default 1), runs niced, never touches
# other users' jobs. All holdout signals must come from this one machine.
#
# Launch on waam-hpc:
#   cd ~/Downloads/Kronos
#   nohup env CARD=1 ./scripts/hpc_queue_holdout.sh > logs/queue_holdout.out 2>&1 &
# Pull results back to the laptop:
#   ./scripts/sync_holdout_from_hpc.sh
set -u
cd ~/Downloads/Kronos
CARD=${CARD:-1}
MEM_MAX=${MEM_MAX:-1024}
UTIL_MAX=${UTIL_MAX:-10}
LOG_DIR=state/experiments/winrate/holdout
mkdir -p "$LOG_DIR/signals" logs
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
export CUDA_VISIBLE_DEVICES=$CARD

echo "$(date -Is) waiting for GPU $CARD (mem<$MEM_MAX MiB, util<$UTIL_MAX%)"
until read -r mem util < <(nvidia-smi -i "$CARD" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ","); \
      [ "$mem" -lt "$MEM_MAX" ] && [ "$util" -lt "$UTIL_MAX" ]; do
  echo "$(date +%T) card $CARD busy (mem $mem MiB, util $util %), waiting"
  sleep 120
done
echo "$(date -Is) card $CARD free; starting holdout_signals"
nice -n 10 .venv/bin/python -m research.winrate holdout_signals > "$LOG_DIR/signals_hpc.log" 2>&1
RC=$?
echo "$(date -Is) holdout_signals exit=$RC" | tee -a "$LOG_DIR/signals_hpc.log"
exit $RC
