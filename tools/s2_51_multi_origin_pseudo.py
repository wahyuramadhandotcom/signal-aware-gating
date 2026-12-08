"""Multi-origin gate end to end on four pseudo origins inside the M5 / Favorita TRAINING
blocks (decision D22; plan section 1J step 3).

The training block of the primary split is cut into four rolling origins exactly as the
confirmatory origins (`sag.origins`: 42-day test, 84-day validation, expanding training,
origin 0 ending on the last training day). The real validation and test blocks are never
touched. Per first stage and origin: trace (unchanged AR-LRX code or `sag.ets_panel`),
per-series and panel-level decisions (`sag.series_gate`); then the multi-origin gates
per series and at panel level (`sag.multi_origin`) and their stability across origins.

No accuracy figure is computed for output, printed or saved: only counts (series, blocks
used, decisions to use the correction, which use validation data only), finiteness,
origin dates and run time.

Resumable: each (first stage, origin) result is cached in <out-dir>/cache_multi_origin_<tag>/
(git-ignored); a run that stops is restarted with the same command and reuses the cache.

    python tools/s2_51_multi_origin_pseudo.py --dataset m5 --n-jobs 4
    python tools/s2_51_multi_origin_pseudo.py --dataset favorita --store-ids 1,20,21,22,29,44 --n-jobs 4

Output: results/stage2/multi_origin_pseudo_<dataset>[_ids...].json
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
from s2_31_ets_panel_pseudo import build                           # noqa: E402
from sag import ets_panel as EP                                    # noqa: E402
from sag import multi_origin as MO                                 # noqa: E402
from sag import origins as OR                                      # noqa: E402
from sag import series_gate as SG                                  # noqa: E402
from sag.trace import A, P, trace_arlrx                            # noqa: E402
from sag.paths import RESULTS                                      # noqa: E402

warnings.filterwarnings("ignore")
FIRST_STAGES = ("linear", "structural", "struct_linear", "ets")
KEEP = ("gate_grid", "g_best", "w_best", "val_rmse", "resid_r2", "y_val", "s1_val", "corrections_val",
        "y_test", "s1_test", "correction_test", "series_val", "days_val", "series_test", "days_test")


def one(kind, ds, n_jobs):
    t0 = time.time()
    if kind == "ets":
        tr = EP.trace_panel_dataset(ds, A.GRID_XGB_ARLRX, sp=7, n_jobs=n_jobs)
    else:
        tr = SG.attach_ids(trace_arlrx(ds, kind, A.GRID_XGB_ARLRX), ds)
    tr = {k: tr[k] for k in KEEP}
    dec = SG.series_decisions(tr, naive_scale=SG.naive_scales_from_dataset(ds))
    return {"trace": tr, "decisions": dec, "excluded": dec.attrs["excluded_series"],
            "panel": SG.panel_decision(tr), "runtime_min": round((time.time() - t0) / 60, 2)}


def finite(df):
    num = df.select_dtypes("number")
    return [c for c in num.columns if not np.all(np.isfinite(num[c]))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["m5", "favorita"], required=True)
    ap.add_argument("--store-ids", default=None)
    ap.add_argument("--first-stages", default=",".join(FIRST_STAGES))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out-dir", default=str(RESULTS / "stage2"))
    args = ap.parse_args()
    P.set_global_seed()
    t0 = time.time()
    ids = [int(x) for x in args.store_ids.split(",")] if args.store_ids else None
    stages = [k for k in FIRST_STAGES if k in args.first_stages.split(",")]
    d, chosen = build(args.dataset, None, ids)
    origins = OR.rolling_origins(OR.training_block_only(d))
    tag = f"_ids{'-'.join(map(str, chosen))}" if ids else ""
    od = Path(args.out_dir)
    cache = od / f"cache_multi_origin_{args.dataset}{tag}"
    cache.mkdir(parents=True, exist_ok=True)
    out = {"script": "tools/s2_51_multi_origin_pseudo.py",
           "note": "four pseudo origins inside the training block; no accuracy computed, printed or saved",
           "dataset": args.dataset, "stores_subset": chosen, "first_stages_run": stages,
           "origins": [m for _, m in origins], "first_stages": {}, "environment": P.environment_stamp()}
    for kind in stages:
        res = []
        for k, (ds, meta) in enumerate(origins):
            f = cache / f"{kind}_origin{k}.pkl"
            if f.exists():
                r = pd.read_pickle(f)
            else:
                r = one(kind, ds, args.n_jobs)
                pd.to_pickle(r, f)
            print(f"{kind} origin {k}: {len(r['decisions'])} series, {r['runtime_min']} min", flush=True)
            res.append(r)
        mo = MO.multi_origin_decisions([r["trace"] for r in res], [r["decisions"] for r in res])
        pmo = MO.multi_origin_decisions([r["trace"] for r in res], [r["panel"] for r in res], panel=True)
        st = MO.stability(mo)
        out["first_stages"][kind] = {
            "per_origin": [{"origin": k, "n_series_decided": int(len(r["decisions"])),
                            "excluded_series": {a: len(b) for a, b in r["excluded"].items()},
                            "trace_and_decisions_min": r["runtime_min"]} for k, r in enumerate(res)],
            "multi_origin_rows": int(len(mo)),
            "n_val_blocks_used_by_origin": {int(k): {int(a): int(b) for a, b in g.value_counts().sort_index().items()}
                                            for k, g in mo.groupby("origin").n_val_blocks_used},
            "n_past_test_blocks_by_origin": {int(k): {int(a): int(b) for a, b in g.value_counts().sort_index().items()}
                                             for k, g in mo.groupby("origin").n_past_test_blocks},
            "n_correction_used_by_gate_and_origin": {g: {int(k): int(v) for k, v in
                                                         (mo[f"{g}_w"] > 0).groupby(mo.origin).sum().items()}
                                                     for g in MO.GATES},
            "n_series_at_all_origins": int(st.series.nunique()),
            "non_finite_columns_series": finite(mo), "non_finite_columns_panel": finite(pmo),
            "non_finite_stability": bool(not np.all(np.isfinite(st.sd_w))),
            "panel_rows": int(len(pmo))}
        out["first_stages"][kind]["all_finite"] = not (finite(mo) or finite(pmo) or
                                                      out["first_stages"][kind]["non_finite_stability"])
        print(kind, json.dumps({k: v for k, v in out["first_stages"][kind].items()
                                if k not in ("n_correction_used_by_gate_and_origin",)}), flush=True)
    out["all_finite"] = all(v["all_finite"] for v in out["first_stages"].values())
    out["runtime_min_total"] = round((time.time() - t0) / 60, 2)
    name = f"multi_origin_pseudo_{args.dataset}{tag}"
    if stages != list(FIRST_STAGES):
        name += "_" + "-".join(stages)
    (od / f"{name}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nall finite: {out['all_finite']}, {out['runtime_min_total']} min")
    return 0 if out["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
