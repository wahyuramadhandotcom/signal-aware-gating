"""Stage 1f (RQ4): AR-LRX with an ETS first stage on the 32 PharmaSales configurations.

For every configuration of exp05c/exp14 (same datasets, `lag_rule="pacf_train"`), runs
`sag.ets_stage1.trace_arlrx_ets` and checks the ETS-alone part against exp14:
selected specification and test RMSE of ETS rolling one-step (exp14_pharma_ets.csv).
ETS is fitted by numerical optimisation, so the check reports the absolute differences
rather than demanding bit-identity.

    python tools/s1f_trace_pharma_ets.py            # 32 configurations
    python tools/s1f_trace_pharma_ets.py --quick    # 2 categories, smoke test

Outputs (results/stage1/): s1f_trace_pharma_ets.npz (not tracked),
  s1f_trace_pharma_ets_check.csv, s1f_trace_pharma_ets.meta.json
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.ets_stage1 import E14, P, trace_arlrx_ets  # noqa: E402
from sag.paths import ARLRX, DEV_RESULTS, RESULTS   # noqa: E402

warnings.filterwarnings("ignore")
CATEGORIES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]
GRANS = [("daily", ARLRX / "data/raw/pharma-sales/salesdaily.csv", 7),
         ("weekly", ARLRX / "data/raw/pharma-sales/salesweekly.csv", 52)]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    P.set_global_seed()
    cats = CATEGORIES[:2] if args.quick else CATEGORIES
    name = "s1f_trace_pharma_ets" + ("_quick" if args.quick else "")
    out = RESULTS / "stage1"
    out.mkdir(parents=True, exist_ok=True)
    ref = pd.read_csv(DEV_RESULTS / "exp14_pharma_ets.csv")
    ref = ref[ref.model == "ETS rolling 1-step"].set_index(["granularity", "category", "feature_set"])

    arrays, checks = {}, []
    t0 = time.time()
    for gran, path, sp in GRANS:
        raw = pd.read_csv(path)
        for cat in cats:
            for fs in P.FEATURE_SETS:
                d = P.build_pharma_dataset(raw, cat, fs, seasonal_period=sp, lag_rule="pacf_train")
                tr = trace_arlrx_ets(d, sp, P.GRID_XGB_PHARMA)
                r = ref.loc[(gran, cat, fs)]
                rp = ast.literal_eval(r["params"])
                spec = json.loads(tr["ets_spec"])
                ets_rmse = rmse(tr["y_test"], tr["s1_test"])
                row = {"granularity": gran, "category": cat, "feature_set": fs, "ets_spec": tr["ets_spec"],
                       "spec_equal_exp14": (spec["trend"], spec["damped"], spec["seasonal"]) ==
                                           (rp["trend"], rp["damped"], rp["seasonal"]),
                       "ets_test_RMSE": ets_rmse, "exp14_ets_test_RMSE": float(r["test_RMSE"]),
                       "ets_rmse_abs_diff": abs(ets_rmse - float(r["test_RMSE"])),
                       "n_fallback_folds": tr["n_fallback_folds"], "g_best": tr["g_best"],
                       "gate_w": tr["w_best"], "resid_val_r2": tr["resid_r2"][tr["g_best"]],
                       "arlrx_ets_test_RMSE": rmse(tr["y_test"], tr["test_pred"])}
                checks.append(row)
                key = f"{gran}|{cat}|{fs}"
                for a in ("y_val", "s1_val", "residual_val", "corrections_val", "resid_r2", "val_rmse",
                          "val_pred", "y_test", "s1_test", "correction_test", "test_pred"):
                    arrays[f"{key}|{a}"] = tr[a]
                arrays[f"{key}|g_best"] = np.array(tr["g_best"])
                arrays[f"{key}|w_best"] = np.array(tr["w_best"])
                print(f"  {key:22s} ETS {row['ets_spec']:52s} spec {'=' if row['spec_equal_exp14'] else '!='} exp14, "
                      f"|dRMSE| {row['ets_rmse_abs_diff']:.2e}, w={tr['w_best']:.1f} "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    arrays["gate_grid"] = np.asarray(E14.A.GATE_GRID, dtype=float)
    npz = out / f"{name}.npz"
    np.savez_compressed(npz, **arrays)
    df = pd.DataFrame(checks)
    df.to_csv(out / f"{name}_check.csv", index=False)
    meta = {"script": "tools/s1f_trace_pharma_ets.py", "quick": args.quick, "configurations": len(df),
            "spec_equal_exp14": int(df.spec_equal_exp14.sum()),
            "max_ets_rmse_abs_diff": float(df.ets_rmse_abs_diff.max()),
            "n_fallback_folds_total": int(df.n_fallback_folds.sum()),
            "runtime_min": round((time.time() - t0) / 60, 2),
            "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(), "environment": P.environment_stamp()}
    (out / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nETS specification equal to exp14: {meta['spec_equal_exp14']}/{len(df)}; "
          f"max |dRMSE| vs exp14 {meta['max_ets_rmse_abs_diff']:.2e}; fallback folds {meta['n_fallback_folds_total']}")
    print(f"Runtime {meta['runtime_min']} min -> results/stage1/{name}*")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
