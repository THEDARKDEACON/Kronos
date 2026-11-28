#!/bin/bash
# Pull HPC daily signal outputs back to this laptop. Safe to re-run (rsync).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/state/experiments/daily"
mkdir -p "$DEST/signals" "$DEST"
rsync -avz --progress \
  waam-hpc:Downloads/Kronos/state/experiments/daily/signals/ \
  "$DEST/signals/"
rsync -avz \
  waam-hpc:Downloads/Kronos/state/experiments/daily/generate_hpc.log \
  "$DEST/" 2>/dev/null || true
echo "signals on laptop: $(ls "$DEST/signals" | wc -l)"
tail -3 "$DEST/generate_hpc.log" 2>/dev/null || true
