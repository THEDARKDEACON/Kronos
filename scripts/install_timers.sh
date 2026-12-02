#!/bin/bash
# Install and enable the Kronos user timers on this machine (laptop GPU host).
# Enabling kronos-paper.timer STARTS PAPER TRADING (KRONOS_MODE from .env).
#   ./scripts/install_timers.sh            # install both, enable both
#   ./scripts/install_timers.sh shadow     # install both, enable only the dry shadow book
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HOME/.config/systemd/user"
mkdir -p "$DEST" "$ROOT/logs"
cp "$ROOT"/deploy/systemd/kronos-*.{service,timer} "$DEST/"
systemctl --user daemon-reload
systemctl --user enable --now kronos-shadow-sp1500.timer
if [ "${1:-all}" != "shadow" ]; then
  systemctl --user enable --now kronos-paper.timer
fi
systemctl --user list-timers 'kronos-*' --no-pager
echo "Runs while you are logged in. To run while logged out: loginctl enable-linger $USER"
