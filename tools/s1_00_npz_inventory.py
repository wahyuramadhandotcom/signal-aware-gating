"""Stage 1, step 0: inventory of the saved AR-LRX prediction archives.

Read-only. Lists every array stored in each *.npz of the development data (name, shape,
dtype) so that the Stage 1 analyses address arrays by their real names.
Output: results/stage1/npz_inventory.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.paths import DEV_RESULTS, RESULTS  # noqa: E402

out_dir = RESULTS / "stage1"
out_dir.mkdir(parents=True, exist_ok=True)
rows = []
for path in sorted(DEV_RESULTS.rglob("*.npz")):
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            a = z[key]
            rows.append({"file": path.relative_to(DEV_RESULTS).as_posix(), "array": key,
                         "shape": "x".join(map(str, a.shape)), "dtype": str(a.dtype)})
with open(out_dir / "npz_inventory.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["file", "array", "shape", "dtype"])
    w.writeheader()
    w.writerows(rows)
print(f"{len(rows)} arrays in {len({r['file'] for r in rows})} files -> results/stage1/npz_inventory.csv")
