#!/bin/bash
# Twin-style queue: wait for GPU card idle, then run Stage 9 Gate B Monday N=30 generate.
# CARD=1 by default. Does not touch other users' jobs or GPU 0. Never kills foreign PIDs.
#
# Launch on WAAM-HPC:
#   cd ~/Downloads/Kronos
#   nohup env CARD=1 ./scripts/hpc_queue_path_n.sh > logs/queue_path_n.out 2>&1 &
#
# After signals land, evaluate:
#   .venv/bin/python -m research.performance_levers path_n
set -u
cd ~/Downloads/Kronos
CARD=${CARD:-1}
MEM_MAX=${MEM_MAX:-1024}
UTIL_MAX=${UTIL_MAX:-10}
LOG_DIR=state/experiments/performance_levers
mkdir -p "$LOG_DIR" "$LOG_DIR/signals_n30" logs
export PATH="$HOME/.local/bin:$PATH"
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
echo "$(date -Is) card $CARD free (mem $mem MiB, util $util %); starting path_n_generate (N=30 Mondays)"

( while :; do nvidia-smi -i "$CARD" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 30; done ) \
  > "logs/gpu_path_n_card${CARD}.csv" &
SAMP=$!

nice -n 10 .venv/bin/python -m research.performance_levers path_n_generate \
  > "$LOG_DIR/path_n_generate_hpc.log" 2>&1
RC=$?

kill $SAMP 2>/dev/null || true
echo "$(date -Is) path_n_generate exit=$RC" | tee -a "$LOG_DIR/path_n_generate_hpc.log"
exit $RC
