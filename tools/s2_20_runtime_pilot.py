"""Stage 2, runtime pilot: how long will the confirmatory runs take? (pre-registration item)

Uses ONLY the training block of M5 and Favorita, re-split 70/15/15 by date into a pseudo
train / validation / test. The real validation and test blocks are never touched, and no
accuracy figure is computed, printed or saved: the script records run time and row counts
only.

  * AR-LRX trace (`sag.trace.trace_arlrx`, grid GRID_XGB_ARLRX) with the structural-linear
    first stage on the pseudo split, timed;
  * ETS: the five candidate specifications fitted on 10 series of the training block,
    timed per series;
  * extrapolation to the full runs, assuming run time proportional to training rows.

    python tools/s2_20_runtime_pilot.py

Output: results/stage2/runtime_pilot.json
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.ets_stage1 import E14                                  # noqa: E402
from sag.favorita import build_favorita_dataset, build_favorita_frame  # noqa: E402
from sag.m5 import build_m5_dataset, build_m5_frame             # noqa: E402
from sag.paths import RESULTS                                   # noqa: E402
from sag.trace import A, P, trace_arlrx                         # noqa: E402

warnings.filterwarnings("ignore")


def pseudo(d):
    """Training block only, re-split 70/15/15 by date."""
    fr = d.frame.iloc[:d.i_train_end].reset_index(drop=True)
    dates = np.sort(fr["Date"].unique())
    i_tr, i_va = P.chrono_split_bounds(len(dates), P.SPLIT_RATIOS)
    return dataclasses.replace(d, frame=fr, i_train_end=int((fr.Date < dates[i_tr]).sum()),
                               i_val_end=int((fr.Date < dates[i_va]).sum()))


def ets_time(d, n_series=10, sp=7):
    fr = d.frame.iloc[:d.i_train_end]
    ids = np.sort(fr.Store.unique())[:: max(1, fr.Store.nunique() // n_series)][:n_series]
    t0 = time.time()
    for s in ids:
        y = fr.loc[fr.Store == s, d.target_col].to_numpy(float)
        n_tr, n_va = int(len(y) * 0.70), int(len(y) * 0.85)
        for spec in E14.SPECS:
            try:
                E14.ets_one_step(y, n_tr, n_va, spec, sp)
            except Exception:
                pass
    return (time.time() - t0) / len(ids)


def main():
    P.set_global_seed()
    out = {"note": "training block only; no accuracy computed", "environment": P.environment_stamp()}
    builders = {"M5": lambda: build_m5_dataset(build_m5_frame()),
                "Favorita": lambda: build_favorita_dataset(build_favorita_frame()[0])[0]}
    for name, build in builders.items():
        t0 = time.time()
        d = build()
        t_build = time.time() - t0
        p = pseudo(d)
        t0 = time.time()
        trace_arlrx(p, "struct_linear", A.GRID_XGB_ARLRX)
        t_run = time.time() - t0
        s_ets = ets_time(d)
        scale = d.i_train_end / p.i_train_end
        out[name] = {"build_min": round(t_build / 60, 2),
                     "pilot_rows_train_val_test": [p.i_train_end, p.i_val_end - p.i_train_end, len(p.frame) - p.i_val_end],
                     "full_rows_train_val_test": [d.i_train_end, d.i_val_end - d.i_train_end, len(d.frame) - d.i_val_end],
                     "pilot_arlrx_run_min": round(t_run / 60, 2),
                     "estimated_full_arlrx_run_min": round(t_run * scale / 60, 1),
                     "ets_seconds_per_series_5_specs": round(s_ets, 2),
                     "n_series": int(d.frame.Store.nunique()),
                     "estimated_ets_selection_min_all_series": round(s_ets * d.frame.Store.nunique() / 60, 1)}
        print(name, json.dumps(out[name]), flush=True)
    (RESULTS / "stage2").mkdir(parents=True, exist_ok=True)
    (RESULTS / "stage2" / "runtime_pilot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
