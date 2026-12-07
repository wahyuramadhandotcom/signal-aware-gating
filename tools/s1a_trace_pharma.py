"""Stage 1a (PharmaSales): validation trace of AR-LRX [linear], with identity checks.

Rebuilds the 32 PharmaSales configurations of exp05c exactly as the notebook
external/arlrx/notebooks/exp05c_pharma_arlrx.ipynb does, and for each configuration

  1. runs `trace_arlrx` (sag.trace), which also keeps the validation components;
  2. runs the published `run_arlrx` on the same dataset;
  3. checks that (1) and (2) are identical (internal check, float64, exact);
  4. checks (1) against the saved exp05c results (stored check): test predictions
     against exp05c_pharma_arlrx_predictions.npz (float32, exact), and gate weight,
     residual R2, test RMSE and hyperparameters against exp05c_pharma_arlrx.csv.

Only (4) depends on the operating system: tree models reproduce bit for bit only on the
platform that produced the saved results (Windows reference machine).

    python tools/s1a_trace_pharma.py           # 32 configurations
    python tools/s1a_trace_pharma.py --quick   # 2 categories, smoke test

Outputs (results/stage1/):
  s1a_trace_pharma.npz          validation and test components (not tracked by git)
  s1a_trace_pharma_check.csv    one row per configuration with every check
  s1a_trace_pharma.meta.json    environment, runtime, SHA-256 of the npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.paths import ARLRX, DEV_RESULTS, RESULTS  # noqa: E402
from sag.trace import A, P, trace_arlrx            # noqa: E402

warnings.filterwarnings("ignore")
CATEGORIES = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]
GRANS = [("daily", ARLRX / "data/raw/pharma-sales/salesdaily.csv", 7),
         ("weekly", ARLRX / "data/raw/pharma-sales/salesweekly.csv", 52)]
MODEL = "AR-LRX [linear]"
REF = "exp05c_pharma_arlrx"


def same(a, b) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    P.set_global_seed()
    cats = CATEGORIES[:2] if args.quick else CATEGORIES
    name = "s1a_trace_pharma" + ("_quick" if args.quick else "")
    out_dir = RESULTS / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_npz = np.load(DEV_RESULTS / f"{REF}_predictions.npz")
    ref_csv = pd.read_csv(DEV_RESULTS / f"{REF}.csv")
    ref_csv = ref_csv[ref_csv.model == MODEL].set_index(["granularity", "category", "feature_set"])

    arrays, checks = {}, []
    t0 = time.time()
    for gran, path, sp in GRANS:
        raw = pd.read_csv(path)
        for cat in cats:
            for fs in P.FEATURE_SETS:
                d = P.build_pharma_dataset(raw, cat, fs, seasonal_period=sp, lag_rule="pacf_train")
                tr = trace_arlrx(d, "linear", P.GRID_XGB_PHARMA)
                row = A.run_arlrx(MODEL, d, "linear", P.GRID_XGB_PHARMA)
                key = f"{gran}|{cat}|{fs}"

                # internal check: trace == run_arlrx, same session, exact
                internal = {
                    "int_test_pred_equal": bool(np.array_equal(tr["test_pred"], row["_test_pred"])),
                    "int_val_pred_equal": bool(np.array_equal(tr["val_pred"], row["_val_pred"])),
                    "int_gate_w_equal": tr["w_best"] == row["gate_w"],
                    "int_resid_r2_equal": same(tr["resid_r2"][tr["g_best"]], row["resid_val_r2"]),
                    "int_params_equal": json.dumps(tr["grid"][tr["g_best"]], sort_keys=True,
                                                   default=str) == row["params"],
                }
                # stored check: trace == saved exp05c results
                saved = ref_npz[f"{key}|{MODEL}|test_pred"]
                mine = tr["test_pred"].astype(np.float32)
                ref = ref_csv.loc[(gran, cat, fs)]
                test_rmse = float(np.sqrt(np.mean((tr["y_test"] - tr["test_pred"]) ** 2)))
                stored = {
                    "sto_test_pred_equal": bool(np.array_equal(mine, saved)),
                    "sto_test_pred_max_abs_diff": float(np.max(np.abs(mine.astype(float) - saved))),
                    "sto_gate_w_equal": tr["w_best"] == float(ref["gate_w"]),
                    "sto_resid_r2_abs_diff": abs(tr["resid_r2"][tr["g_best"]] - float(ref["resid_val_r2"])),
                    "sto_test_rmse_abs_diff": abs(test_rmse - float(ref["test_RMSE"])),
                    "sto_params_equal": json.dumps(tr["grid"][tr["g_best"]], sort_keys=True,
                                                   default=str) == ref["params"],
                }
                checks.append({"granularity": gran, "category": cat, "feature_set": fs,
                               "n_val": len(tr["y_val"]), "n_test": len(tr["y_test"]),
                               "g_best": tr["g_best"], "gate_w": tr["w_best"],
                               "resid_val_r2": tr["resid_r2"][tr["g_best"]],
                               "test_RMSE": test_rmse, **internal, **stored})
                for k in ("y_val", "s1_val", "residual_val", "corrections_val", "resid_r2",
                          "val_rmse", "val_pred", "y_test", "s1_test", "correction_test",
                          "test_pred"):
                    arrays[f"{key}|{k}"] = tr[k]
                arrays[f"{key}|g_best"] = np.array(tr["g_best"])
                arrays[f"{key}|w_best"] = np.array(tr["w_best"])
                print(f"  {key:22s} internal {'OK' if all(internal.values()) else 'FAIL'}  "
                      f"stored {'OK' if stored['sto_test_pred_equal'] else 'DIFF'}  "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    arrays["gate_grid"] = np.asarray(A.GATE_GRID, dtype=float)
    arrays["param_grid_json"] = np.array(json.dumps(P.param_grid_list(P.GRID_XGB_PHARMA), default=str))
    npz_path = out_dir / f"{name}.npz"
    np.savez_compressed(npz_path, **arrays)
    df = pd.DataFrame(checks)
    df.to_csv(out_dir / f"{name}_check.csv", index=False)

    int_cols = [c for c in df.columns if c.startswith("int_")]
    n = len(df)
    n_int = int(df[int_cols].all(axis=1).sum())
    n_sto = int(df["sto_test_pred_equal"].sum())
    meta = {"script": "tools/s1a_trace_pharma.py", "configurations": n,
            "internal_identical": n_int, "stored_test_pred_identical": n_sto,
            "stored_gate_w_equal": int(df["sto_gate_w_equal"].sum()),
            "stored_params_equal": int(df["sto_params_equal"].sum()),
            "max_stored_resid_r2_abs_diff": float(df["sto_resid_r2_abs_diff"].max()),
            "max_stored_test_rmse_abs_diff": float(df["sto_test_rmse_abs_diff"].max()),
            "runtime_min": round((time.time() - t0) / 60, 2),
            "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
            "environment": P.environment_stamp()}
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nInternal check (trace == run_arlrx): {n_int}/{n}")
    print(f"Stored check (test predictions identical to {REF}): {n_sto}/{n}")
    print(f"  gate w equal {meta['stored_gate_w_equal']}/{n}, params equal {meta['stored_params_equal']}/{n}, "
          f"max |dR2res| {meta['max_stored_resid_r2_abs_diff']:.3g}, "
          f"max |dRMSE| {meta['max_stored_test_rmse_abs_diff']:.3g}")
    print(f"Runtime {meta['runtime_min']} min -> results/stage1/{name}*")
    return 0 if n_int == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
