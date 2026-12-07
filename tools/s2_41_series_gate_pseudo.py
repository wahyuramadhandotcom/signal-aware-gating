"""Per-series gate decisions end to end on the pseudo split of the M5 / Favorita TRAINING
blocks (decision D22; plan section 1J step 2).

Same pseudo split as `tools/s2_20_runtime_pilot.py` and `tools/s2_31_ets_panel_pseudo.py`:
the training block re-split 70/15/15 by date; the real validation and test blocks are
never touched. For every first stage (linear, structural, structural-linear through the
unchanged AR-LRX code via `sag.trace.trace_arlrx`; ETS through `sag.ets_panel`), the
script makes the per-series and panel-level decisions of `sag.series_gate` and checks
that every outcome is finite and that the first stages share their common series.

No accuracy figure is computed for output, printed or saved: only counts of series, of
blocks and of decisions to use the correction (validation data only), finiteness, the
number of common series, and run time.

    python tools/s2_41_series_gate_pseudo.py --dataset m5
    python tools/s2_41_series_gate_pseudo.py --dataset favorita --n-jobs 4
    python tools/s2_41_series_gate_pseudo.py --dataset favorita --store-ids 1,20,29,44,53
    python tools/s2_41_series_gate_pseudo.py --dataset m5 --first-stages linear,ets   # partial

Output: results/stage2/series_gate_pseudo_<dataset>[_ids...].json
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
from s2_31_ets_panel_pseudo import build                           # noqa: E402
from sag import ets_panel as EP                                    # noqa: E402
from sag import series_gate as SG                                  # noqa: E402
from sag.trace import A, P, trace_arlrx                            # noqa: E402
from sag.paths import RESULTS                                      # noqa: E402

warnings.filterwarnings("ignore")
FIRST_STAGES = ("linear", "structural", "struct_linear", "ets")


def finite_report(df: pd.DataFrame) -> dict:
    """Outcome columns must be finite; signal statistics may be NaN only for flagged
    zero-variance series (centred R2res undefined)."""
    keep = df[~df.zero_var_residual]
    num = keep.select_dtypes("number").drop(columns=["naive_scale"], errors="ignore")
    bad = [c for c in num.columns if not np.all(np.isfinite(num[c]))]
    return {"n_columns": int(df.shape[1]), "non_finite_columns": bad, "all_finite": not bad}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["m5", "favorita"], required=True)
    ap.add_argument("--stores", type=int, default=None)
    ap.add_argument("--store-ids", default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--first-stages", default=",".join(FIRST_STAGES),
                    help="comma-separated subset of " + ",".join(FIRST_STAGES))
    ap.add_argument("--out-dir", default=str(RESULTS / "stage2"))
    args = ap.parse_args()
    P.set_global_seed()
    t0 = time.time()
    ids = [int(x) for x in args.store_ids.split(",")] if args.store_ids else None
    stages = [k for k in FIRST_STAGES if k in args.first_stages.split(",")]
    d, chosen = build(args.dataset, args.stores, ids)
    p = pseudo(d)
    scale = SG.naive_scales_from_dataset(p)
    out = {"script": "tools/s2_41_series_gate_pseudo.py",
           "note": "pseudo split of the training block only; no accuracy computed, printed or saved",
           "dataset": args.dataset, "stores_subset": chosen,
           "pseudo_rows_train_val_test": [p.i_train_end, p.i_val_end - p.i_train_end, len(p.frame) - p.i_val_end],
           "n_series_panel": int(p.frame.Store.nunique()),
           "n_series_naive_scale_undefined": int(scale.isna().sum()),
           "naive_scale_positive_where_defined": bool(np.all(scale.dropna() > 0)),
           "first_stages": {}, "environment": P.environment_stamp()}
    tables = {}
    out["first_stages_run"] = stages
    for kind in stages:
        t1 = time.time()
        if kind == "ets":
            tr = EP.trace_panel_dataset(p, A.GRID_XGB_ARLRX, sp=7, n_jobs=args.n_jobs)
        else:
            tr = SG.attach_ids(trace_arlrx(p, kind, A.GRID_XGB_ARLRX), p)
        t2 = time.time()
        df = SG.series_decisions(tr, naive_scale=scale)
        pdn = SG.panel_decision(tr)
        t3 = time.time()
        tables[kind] = df
        out["first_stages"][kind] = {
            "n_series": int(len(df)), "n_zero_var_residual": int(df.zero_var_residual.sum()),
            "excluded_series": {k: len(v) for k, v in df.attrs["excluded_series"].items()},
            "excluded_series_ids": df.attrs["excluded_series"],
            "n_blocks_min_median_max": [int(df.n_blocks.min()), float(df.n_blocks.median()), int(df.n_blocks.max())],
            "n_series_below_min_blocks": int((df.n_blocks < SG.MIN_BLOCKS).sum()),
            "n_correction_used_by_rule": {r: int((df[f"{r}_w"] > 0).sum()) for r in SG.ONOFF},
            "panel_level_correction_used_by_rule": {r: bool(pdn[f"{r}_w"] > 0) for r in SG.ONOFF},
            "series_table": finite_report(df),
            "panel_level_all_finite": bool(all(np.isfinite(v) for k, v in pdn.items()
                                               if isinstance(v, (float, np.floating)) and not k.startswith("R2"))),
            "runtime_min": {"trace": round((t2 - t1) / 60, 2), "decisions": round((t3 - t2) / 60, 2)}}
        print(kind, json.dumps(out["first_stages"][kind]), flush=True)
    common = SG.common_series(tables)
    out["n_common_series"] = int(len(common))
    out["series_only_in_some_first_stages"] = int(len(set().union(*[set(t.series) for t in tables.values()])) - len(common))
    out["all_finite"] = all(v["series_table"]["all_finite"] and v["panel_level_all_finite"]
                            for v in out["first_stages"].values())
    out["runtime_min_total"] = round((time.time() - t0) / 60, 2)
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    tag = (f"_ids{'-'.join(map(str, chosen))}" if ids else f"_stores{args.stores}" if args.stores else "")
    if stages != list(FIRST_STAGES):
        tag += "_" + "-".join(stages)
    (od / f"series_gate_pseudo_{args.dataset}{tag}.json").write_text(json.dumps(out, indent=2, default=str),
                                                                       encoding="utf-8")
    print(f"\ncommon series: {out['n_common_series']}, all finite: {out['all_finite']}, "
          f"{out['runtime_min_total']} min")
    return 0 if out["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
