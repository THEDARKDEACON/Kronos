#!/bin/bash
# Pull HPC holdout signals back to this laptop (overwrites same-named files). Safe to re-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/state/experiments/winrate/holdout"
mkdir -p "$DEST/signals"
rsync -az waam-hpc:Downloads/Kronos/state/experiments/winrate/holdout/signals/ "$DEST/signals/"
rsync -az waam-hpc:Downloads/Kronos/state/experiments/winrate/holdout/signals_hpc.log "$DEST/" 2>/dev/null || true
echo "holdout signals on laptop: $(ls "$DEST/signals" | wc -l)"
tail -2 "$DEST/signals_hpc.log" 2>/dev/null || true
