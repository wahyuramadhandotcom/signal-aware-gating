"""Inference end to end on the pseudo origins inside the M5 / Favorita TRAINING blocks
(decision D22; plan section 1J step 4).

Uses the four pseudo origins of `tools/s2_51_multi_origin_pseudo.py` (same cache; a
missing cache entry is rebuilt). Origin 0 stands in for the primary split (H1-H3, H6,
H7), the four origins for the rolling origins (H4) and, again, for the earthquake family
(H5). Also runs the panel accuracy procedures (`panel_compare`, main rule vs scalar gate,
origin 0) and the per-series DM test.

No estimate, interval, p-value or hypothesis decision is printed or saved: the output
records, per hypothesis, the numbers of series and units and whether every quantity
could be computed (finite), plus the finiteness of the panel procedures and run time.

    python tools/s2_61_inference_pseudo.py --dataset m5 --n-jobs 4
    python tools/s2_61_inference_pseudo.py --dataset favorita --store-ids 1,20,21,22,29,44 --n-jobs 4
    python tools/s2_61_inference_pseudo.py --dataset favorita --store-ids 1,20,21,22,29,44 --first-stages linear,ets

Output: results/stage2/inference_pseudo_<dataset>[_ids...].json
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
import s2_51_multi_origin_pseudo as S51                             # noqa: E402
from sag import inference as I                                     # noqa: E402
from sag import multi_origin as MO                                 # noqa: E402
from sag import origins as OR                                      # noqa: E402
from sag.trace import P                                            # noqa: E402
from sag.paths import RESULTS                                      # noqa: E402

warnings.filterwarnings("ignore")


def evaluable(row) -> dict:
    need = ["estimate"] + (["ci_lo", "ci_hi"] if row["hypothesis"] in ("H1", "H3", "H6a") else ["p"])
    return {"n_series": None if pd.isna(row["n_series"]) else int(row["n_series"]),
            "n_units": None if pd.isna(row["n_units"]) else int(row["n_units"]),
            "computable": bool(all(np.isfinite(float(row[c])) for c in need))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["m5", "favorita"], required=True)
    ap.add_argument("--store-ids", default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--n-boot", type=int, default=I.N_BOOT)
    ap.add_argument("--first-stages", default=",".join(S51.FIRST_STAGES))
    ap.add_argument("--out-dir", default=str(RESULTS / "stage2"))
    args = ap.parse_args()
    P.set_global_seed()
    t0 = time.time()
    ids = [int(x) for x in args.store_ids.split(",")] if args.store_ids else None
    d, chosen = build(args.dataset, None, ids)
    origins = OR.rolling_origins(OR.training_block_only(d))
    tag = f"_ids{'-'.join(map(str, chosen))}" if ids else ""
    od = Path(args.out_dir)
    cache = od / f"cache_multi_origin_{args.dataset}{tag}"
    cache.mkdir(parents=True, exist_ok=True)
    stages = [k for k in S51.FIRST_STAGES if k in args.first_stages.split(",")]
    res = {}
    for kind in stages:
        res[kind] = []
        for k, (ds, _) in enumerate(origins):
            f = cache / f"{kind}_origin{k}.pkl"
            if f.exists():
                r = pd.read_pickle(f)
            else:
                r = S51.one(kind, ds, args.n_jobs)
                pd.to_pickle(r, f)
            res[kind].append(r)
        print(f"{kind}: 4 origins ready", flush=True)
    t1 = time.time()
    primary = I.primary_units({k: v[0]["decisions"] for k, v in res.items()})
    mo = I.multi_origin_units({k: MO.multi_origin_decisions([r["trace"] for r in v], [r["decisions"] for r in v])
                               for k, v in res.items()})
    hyp = I.finalise(I.run_dataset(args.dataset, primary, mo, mo, B=args.n_boot))
    t2 = time.time()
    out = {"script": "tools/s2_61_inference_pseudo.py",
           "note": "pseudo origins inside the training block; no estimate, interval, p-value or decision saved",
           "dataset": args.dataset, "stores_subset": chosen, "n_boot": args.n_boot, "first_stages_run": stages,
           "origins": [m for _, m in origins],
           "primary_units": {"n_units": int(len(primary)), "n_series": int(primary.series.nunique()),
                             "first_stages": sorted(primary.first_stage.unique())},
           "hypotheses": {f"{r['dataset']}|{r['hypothesis']}": evaluable(r) for _, r in hyp.iterrows()
                          if r["dataset"] != "all"},
           "runtime_min": {"hypotheses": round((t2 - t1) / 60, 2)}}
    panel = {}
    for kind, v in res.items():
        tr, dec = v[0]["trace"], v[0]["decisions"]
        pm, ps = I.rule_test_predictions(tr, dec, "sa_main"), I.rule_test_predictions(tr, dec, "scalar")
        keep = np.isfinite(pm) & np.isfinite(ps)
        y = np.expm1(np.asarray(tr["y_test"], float)[keep])
        a, b = np.expm1(pm[keep]), np.expm1(ps[keep])
        ser, day = np.asarray(tr["series_test"])[keep], np.asarray(tr["days_test"])[keep]
        idx = I.panel_index(ser, day)
        row = I.panel_compare(y, a, b, idx, I.panel_draws(idx, B=args.n_boot, seed=P.SEED))
        numeric = {k: v for k, v in row.items() if isinstance(v, (int, float, np.floating, np.integer))}
        identical = bool(np.array_equal(a, b))
        dm_finite = dm_same = dm_nan_other = 0
        for s in np.unique(ser):
            m = ser == s
            r = I.dm_hln(y[m], a[m], b[m])
            if np.isfinite(r["DM"]):
                dm_finite += 1
            elif np.array_equal(a[m], b[m]):
                dm_same += 1
            else:
                dm_nan_other += 1
        panel[kind] = {"n_rows": int(keep.sum()), "n_series": idx["nS"], "n_dates": idx["nD"],
                       "forecasts_identical": identical,
                       "non_finite_fields": sorted(k for k, v in numeric.items() if not np.isfinite(v)),
                       "per_series_dm_finite": int(dm_finite),
                       "per_series_dm_undefined_identical_forecasts": int(dm_same),
                       "per_series_dm_undefined_other": int(dm_nan_other)}
    out["panel_main_vs_scalar_origin0"] = panel
    out["runtime_min"]["total"] = round((time.time() - t0) / 60, 2)
    out["environment"] = P.environment_stamp()
    print(json.dumps({k: v for k, v in out.items() if k in ("primary_units", "hypotheses",
                                                             "panel_main_vs_scalar_origin0")}, indent=1), flush=True)
    name = f"inference_pseudo_{args.dataset}{tag}"
    if stages != list(S51.FIRST_STAGES):
        name += "_" + "-".join(stages)
    (od / f"{name}.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    ok = all(h["computable"] for h in out["hypotheses"].values())
    print(f"\nall hypotheses computable: {ok}, {out['runtime_min']['total']} min")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
