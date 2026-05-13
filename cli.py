#!/usr/bin/env python3
"""Convenience entry point: `python cli.py ...`.

The actual command tree lives in `flux2_lora.cli`. The installed console
script `flux2-lora` (declared in pyproject.toml) calls the same `app`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from flux2_lora.cli import app

if __name__ == "__main__":
    app()
