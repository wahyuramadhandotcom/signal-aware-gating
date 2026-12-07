"""AR-LRX(ETS) on the pseudo split of the M5 / Favorita TRAINING blocks (decision D22).

Same pseudo split as the runtime pilot (`tools/s2_20_runtime_pilot.py`): the training
block re-split 70/15/15 by date. The real validation and test blocks are never touched.
No accuracy figure is computed, printed or saved: the script records run time, ETS
bookkeeping (status, specification, burn-in, short windows, fallbacks, exclusions),
array sizes and finiteness only.

    python tools/s2_31_ets_panel_pseudo.py --dataset m5
    python tools/s2_31_ets_panel_pseudo.py --dataset favorita --n-jobs 4
    python tools/s2_31_ets_panel_pseudo.py --dataset favorita --stores 6   # smoke test
    python tools/s2_31_ets_panel_pseudo.py --dataset favorita --store-ids 1,20,29,44,53

`--stores K` keeps K Favorita stores (the K/2 latest-opening ones and evenly spaced
others), to exercise late-starting series quickly; the full run uses all stores.

Output: results/stage2/ets_panel_pseudo_<dataset>[_storesK].json (or --out-dir)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_20_runtime_pilot import pseudo                             # noqa: E402
from sag import ets_panel as EP                                    # noqa: E402
from sag.ets_stage1 import A, P                                    # noqa: E402
from sag.paths import RESULTS                                      # noqa: E402

warnings.filterwarnings("ignore")


def build(dataset: str, stores: int | None, store_ids=None):
    if dataset == "m5":
        from sag.m5 import build_m5_dataset, build_m5_frame
        return build_m5_dataset(build_m5_frame()), None
    from sag.favorita import AGG, build_favorita_dataset, build_favorita_frame
    agg = pd.read_csv(AGG, parse_dates=["date"])
    chosen = None
    if store_ids:
        chosen = sorted(store_ids)
        agg = agg[agg.store_nbr.isin(chosen)]
    elif stores:
        opening = agg[agg.sales > 0].groupby("store_nbr")["date"].min().sort_values()
        late = list(opening.index[-(stores // 2):])
        rest = [s for s in opening.index if s not in late]
        chosen = sorted(late + rest[:: max(1, len(rest) // (stores - len(late)))][: stores - len(late)])
        agg = agg[agg.store_nbr.isin(chosen)]
    frame, _ = build_favorita_frame(agg=agg)
    d, _ = build_favorita_dataset(frame)
    return d, chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["m5", "favorita"], required=True)
    ap.add_argument("--stores", type=int, default=None)
    ap.add_argument("--store-ids", default=None, help="comma-separated Favorita store numbers (smoke test)")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out-dir", default=str(RESULTS / "stage2"))
    args = ap.parse_args()
    P.set_global_seed()
    t0 = time.time()
    ids = [int(x) for x in args.store_ids.split(",")] if args.store_ids else None
    d, chosen = build(args.dataset, args.stores, ids)
    p = pseudo(d)
    t_build = time.time() - t0
    tr = EP.trace_panel_dataset(p, A.GRID_XGB_ARLRX, sp=7, n_jobs=args.n_jobs)
    tab = tr["series_table"]
    days = EP.to_days(p.frame[p.date_col])
    finite = {k: bool(np.all(np.isfinite(tr[k]))) for k in
              ("s1_val", "corrections_val", "val_pred", "s1_test", "correction_test", "test_pred")}
    out = {"script": "tools/s2_31_ets_panel_pseudo.py",
           "note": "pseudo split of the training block only; no accuracy computed",
           "dataset": args.dataset, "stores_subset": chosen, "n_jobs": args.n_jobs,
           "constants": {"MIN_FIT": EP.MIN_FIT, "MIN_SEASONAL_FIT": EP.MIN_SEASONAL_FIT, "N_FOLDS": EP.N_FOLDS},
           "pseudo_rows_train_val_test": [p.i_train_end, p.i_val_end - p.i_train_end, len(p.frame) - p.i_val_end],
           "pseudo_dates": {"train_end": str(np.datetime64(int(days[p.i_train_end - 1]), "D")),
                            "val_end": str(np.datetime64(int(days[p.i_val_end - 1]), "D")),
                            "test_end": str(np.datetime64(int(days[-1]), "D"))},
           "ets_summary": tr["ets_summary"],
           "series_train_days": {"min": int(tab.n_train.min()), "median": float(tab.n_train.median()),
                                 "max": int(tab.n_train.max())},
           "all_outputs_finite": finite, "n_grid": len(tr["grid"]),
           "runtime_min": {"build": round(t_build / 60, 2), "ets": round(tr["runtime_s"]["ets"] / 60, 2),
                           "total_trace": round(tr["runtime_s"]["total"] / 60, 2)},
           "environment": P.environment_stamp()}
    print(json.dumps(out, indent=1, default=str), flush=True)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    tag = (f"_ids{'-'.join(map(str, chosen))}" if ids else f"_stores{args.stores}" if args.stores else "")
    (od / f"ets_panel_pseudo_{args.dataset}{tag}.json").write_text(json.dumps(out, indent=2, default=str),
                                                                     encoding="utf-8")
    return 0 if all(finite.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
