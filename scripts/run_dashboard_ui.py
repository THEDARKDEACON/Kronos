#!/usr/bin/env python3
"""Install dashboard-ui deps and start Vite dev server."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UI = ROOT / "dashboard-ui"


def main() -> None:
    if not (UI / "package.json").exists():
        print("dashboard-ui not found", file=sys.stderr)
        sys.exit(1)

    if not (UI / "node_modules").exists():
        print("Installing npm dependencies...")
        subprocess.check_call(["npm", "install"], cwd=UI)

    env = os.environ.copy()
    subprocess.check_call(["npm", "run", "dev"], cwd=UI, env=env)


if __name__ == "__main__":
    main()
