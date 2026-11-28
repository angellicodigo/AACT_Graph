"""Shim pointing to src.annotate for backward compatibility on Minerva cluster jobs."""
from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from annotate import *  # noqa: F401, F403
from annotate import main  # noqa: F401

if __name__ == "__main__":
    main()
