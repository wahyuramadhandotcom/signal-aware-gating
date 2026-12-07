"""Stage 1a (Rossmann): validation trace of AR-LRX with a scalar gate, with identity checks.

Rebuilds the Rossmann variants of exp05b exactly as the notebook
external/arlrx/notebooks/exp05b_rossmann_arlrx_audit.ipynb does (log1p target, grid
A.GRID_XGB_ARLRX, five chronological cross-fitting folds) and, for each variant and
first-stage kind, runs `trace_arlrx` (sag.trace) and checks it against the saved exp05b
results: test predictions, stage-one test predictions and test corrections against
exp05b_rossmann_arlrx_audit_predictions.npz (float32, exact), and gate weight, residual
R2, test RMSE (log and original scale) and hyperparameters against
exp05b_rossmann_arlrx_audit.csv.

One AR-LRX run on full Rossmann takes about 5 to 7 minutes on the reference machine,
so one variant (three first-stage kinds) takes about 15 to 25 minutes.

    python tools/s1a_trace_rossmann.py --variant V3        # one variant (recommended)
    python tools/s1a_trace_rossmann.py --variant all       # V1, V2, V3
    python tools/s1a_trace_rossmann.py --quick             # 80 stores, 1 grid point, smoke test
    add --internal-check to also run the published run_arlrx and compare (doubles runtime)

Outputs (results/stage1/), per variant:
  s1a_trace_rossmann_<variant>.npz          components (not tracked by git)
  s1a_trace_rossmann_<variant>_check.csv    one row per first-stage kind with every check
  s1a_trace_rossmann_<variant>.meta.json    environment, runtime, SHA-256 of the npz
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
VARIANTS = {"V1": "V1_customers_dropped", "V2": "V2_customers_lagged", "V3": "V3_sales_lagged"}
REF = "exp05b_rossmann_arlrx_audit"
QUICK_GRID = {"n_estimators": [300], "max_depth": [6], "learning_rate": [0.1],
              "subsample": [0.8], "colsample_bytree": [0.8], "max_bin": [256]}


def same(a, b) -> bool:
    return (np.isnan(a) and np.isnan(b)) or a == b


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="V3", choices=["V1", "V2", "V3", "all"])
    ap.add_argument("--kinds", default=",".join(A.STAGE1_KINDS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--internal-check", action="store_true")
    args = ap.parse_args()
    P.set_global_seed()
    kinds = [k for k in args.kinds.split(",") if k]
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]
    internal_check = args.internal_check or args.quick
    out_dir = RESULTS / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = P.build_rossmann_frame(ARLRX / "data/raw/rossmann/train.csv",
                                   ARLRX / "data/raw/rossmann/store.csv")
    grid = A.GRID_XGB_ARLRX
    if args.quick:
        keep = np.sort(frame["Store"].unique())[:80]
        frame = frame[frame["Store"].isin(keep)].reset_index(drop=True)
        grid = QUICK_GRID
    if not args.quick:
        ref_npz = np.load(DEV_RESULTS / f"{REF}_predictions.npz")
        ref_csv = pd.read_csv(DEV_RESULTS / f"{REF}.csv").set_index(["feature_set", "model"])

    status = 0
    for v in variants:
        variant = VARIANTS[v]
        d = P.build_rossmann_dataset(frame, variant, target="log1p")
        fr = d.frame
        val_rows = fr.iloc[d.i_train_end:d.i_val_end]
        test_rows = fr.iloc[d.i_val_end:]
        days = lambda s: pd.to_datetime(s).to_numpy().astype("datetime64[D]").astype(np.int64)
        arrays = {"val_store": val_rows["Store"].to_numpy(np.int64), "val_day": days(val_rows[d.date_col]),
                  "test_store": test_rows["Store"].to_numpy(np.int64), "test_day": days(test_rows[d.date_col]),
                  "gate_grid": np.asarray(A.GATE_GRID, dtype=float),
                  "param_grid_json": np.array(json.dumps(P.param_grid_list(grid), default=str))}
        checks = []
        t0 = time.time()
        for kind in kinds:
            model = f"AR-LRX [{kind}]"
            t1 = time.time()
            tr = trace_arlrx(d, kind, grid)
            params_json = json.dumps(tr["grid"][tr["g_best"]], sort_keys=True, default=str)
            y_orig, p_orig = np.expm1(tr["y_test"]), np.expm1(tr["test_pred"])
            row = {"variant": variant, "stage1": kind, "n_val": len(tr["y_val"]),
                   "n_test": len(tr["y_test"]), "g_best": tr["g_best"], "gate_w": tr["w_best"],
                   "resid_val_r2": tr["resid_r2"][tr["g_best"]],
                   "test_RMSE_log": rmse(tr["y_test"], tr["test_pred"]),
                   "test_RMSE_orig": rmse(y_orig, p_orig), "runtime_min": None}
            if internal_check:
                r = A.run_arlrx(model, d, kind, grid, inverse_transform=np.expm1)
                row.update({
                    "int_test_pred_equal": bool(np.array_equal(tr["test_pred"], r["_test_pred"])),
                    "int_val_pred_equal": bool(np.array_equal(tr["val_pred"], r["_val_pred"])),
                    "int_gate_w_equal": tr["w_best"] == r["gate_w"],
                    "int_resid_r2_equal": same(tr["resid_r2"][tr["g_best"]], r["resid_val_r2"]),
                    "int_params_equal": params_json == r["params"]})
            if not args.quick:
                ref = ref_csv.loc[(variant, model)]
                tag = f"{variant}|{model}"
                eq = {}
                for mine, key in ((tr["test_pred"], "test_pred"), (tr["s1_test"], "stage1_test_raw"),
                                  (tr["correction_test"], "test_correction")):
                    saved = ref_npz[f"{tag}|{key}"]
                    m32 = mine.astype(np.float32)
                    eq[f"sto_{key}_equal"] = bool(np.array_equal(m32, saved))
                    eq[f"sto_{key}_max_abs_diff"] = float(np.max(np.abs(m32.astype(float) - saved)))
                row.update(eq)
                row.update({
                    "sto_gate_w_equal": tr["w_best"] == float(ref["gate_w"]),
                    "sto_params_equal": params_json == ref["params"],
                    "sto_resid_r2_abs_diff": abs(row["resid_val_r2"] - float(ref["resid_val_r2"])),
                    "sto_test_rmse_log_abs_diff": abs(row["test_RMSE_log"] - float(ref["test_RMSE"])),
                    "sto_test_rmse_orig_abs_diff": abs(row["test_RMSE_orig"] - float(ref["orig_RMSE"]))})
            row["runtime_min"] = round((time.time() - t1) / 60, 2)
            checks.append(row)
            for k in ("y_val", "s1_val", "residual_val", "corrections_val", "resid_r2", "val_rmse",
                      "val_pred", "y_test", "s1_test", "correction_test", "test_pred"):
                arrays[f"{kind}|{k}"] = tr[k]
            arrays[f"{kind}|g_best"] = np.array(tr["g_best"])
            arrays[f"{kind}|w_best"] = np.array(tr["w_best"])
            flags = [v for k, v in row.items() if k.endswith("_equal")]
            print(f"  {variant:22s} {kind:14s} w={tr['w_best']:.1f} R2res={row['resid_val_r2']:+.4f} "
                  f"checks {'OK' if all(flags) else 'DIFF'} ({row['runtime_min']} min)", flush=True)

        name = f"s1a_trace_rossmann_{v}" + ("_quick" if args.quick else "")
        npz_path = out_dir / f"{name}.npz"
        np.savez_compressed(npz_path, **arrays)
        df = pd.DataFrame(checks)
        df.to_csv(out_dir / f"{name}_check.csv", index=False)
        eq_cols = [c for c in df.columns if c.endswith("_equal")]
        n_ok = int(df[eq_cols].all(axis=1).sum())
        meta = {"script": "tools/s1a_trace_rossmann.py", "variant": variant, "kinds": kinds,
                "quick": args.quick, "internal_check": internal_check,
                "configurations": len(df), "all_checks_passed": n_ok,
                "max_abs_diffs": {c: float(df[c].max()) for c in df.columns if c.endswith("abs_diff")},
                "runtime_min": round((time.time() - t0) / 60, 2),
                "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
                "environment": P.environment_stamp()}
        (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"{variant}: all checks passed {n_ok}/{len(df)}  ({meta['runtime_min']} min) -> results/stage1/{name}*")
        status |= int(n_ok != len(df))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
