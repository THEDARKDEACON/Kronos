#!/usr/bin/env python3
"""Start the Kronos Dashboard API (powers the Figma / React frontend)."""

import os
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

if __name__ == "__main__":
    host = os.getenv("DASHBOARD_API_HOST", "127.0.0.1")
    port = int(os.getenv("DASHBOARD_API_PORT", "8000"))
    uvicorn.run(
        "dashboard_api.app:app",
        host=host,
        port=port,
        reload=os.getenv("DASHBOARD_API_RELOAD", "0") == "1",
    )
