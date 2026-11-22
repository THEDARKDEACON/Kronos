"""Shared logging setup for Kronos modules."""

from __future__ import annotations

import logging
import os
import sys


def get_logger(name: str) -> logging.Logger:
    """Return a module logger; configure root once on first use."""
    root = logging.getLogger("kronos")
    if not root.handlers:
        level_name = os.getenv("KRONOS_LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        )
        root.addHandler(handler)
        root.setLevel(level)
        root.propagate = False
    return logging.getLogger(name if name.startswith("kronos") else f"kronos.{name}")
