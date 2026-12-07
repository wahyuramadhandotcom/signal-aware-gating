"""Fixed locations used by every script in this repository.

Scripts put `<repo>/src` on sys.path and import this package as `sag`; the pinned
AR-LRX code is imported as `src.experiments` after `use_arlrx()`.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARLRX = ROOT / "external" / "arlrx"                 # pinned submodule, tag v1.0-dissertation
RAW = ROOT / "data" / "raw"                          # competition data, git-ignored
DEV_RESULTS = ROOT / "data" / "dev" / "arlrx_results"
DEV_MANIFEST = ROOT / "data" / "dev" / "arlrx_results.sha256"
RESULTS = ROOT / "results"


def use_arlrx() -> None:
    """Make `from src.experiments import arlrx, protocol` import the pinned AR-LRX code."""
    p = str(ARLRX)
    if p not in sys.path:
        sys.path.insert(0, p)
