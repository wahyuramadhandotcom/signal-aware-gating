"""Stage 1c (Rossmann): validation traces of AR-LRX [struct_linear] (scalar gate) at the
four rolling forecast origins of exp07, with identity checks.

Datasets come from `rossmann_frame` and `rossmann_origin_dataset` of the pinned script
external/arlrx/tools/exp07_rolling_origin.py, called unchanged (variant V3, 84-day
validation, 42-day test, origin 0 = latest, seed 42). Each trace is checked against
exp07_rossmann_origins_predictions/origin<k>.npz (test prediction, stage-one test
prediction, test correction, validation prediction; float32, exact) and against
exp07_rossmann_origins.csv (gate weight, residual R2, test RMSE, hyperparameters).
About 5 to 7 minutes per origin on the reference machine.

    python tools/s1c_trace_rossmann_origins.py            # 4 origins
    python tools/s1c_trace_rossmann_origins.py --quick    # 80 stores, 1 grid point, smoke test

Outputs (results/stage1/): s1c_trace_rossmann_origins.npz (not tracked),
  s1c_trace_rossmann_origins_check.csv, s1c_trace_rossmann_origins.meta.json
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
from sag.paths import ARLRX, DEV_RESULTS, RAW, RESULTS  # noqa: E402
from sag.trace import A, P, trace_arlrx            # noqa: E402

sys.path.insert(0, str(ARLRX / "tools"))
import exp07_rolling_origin as E7                   # noqa: E402

# exp07 reads data/raw/... relative to its ROOT; point it to this repository's
# data/raw (git-ignored copies of the competition data, see data/manifests/)
E7.ROOT = str(RAW.parent.parent)

warnings.filterwarnings("ignore")
MODEL, KIND = "AR-LRX [struct_linear]", "struct_linear"
QUICK_GRID = {"n_estimators": [300], "max_depth": [6], "learning_rate": [0.1],
              "subsample": [0.8], "colsample_bytree": [0.8], "max_bin": [256]}


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    E7.Ctx.quick = args.quick
    E7.set_seed(42)
    grid = QUICK_GRID if args.quick else A.GRID_XGB_ARLRX
    name = "s1c_trace_rossmann_origins" + ("_quick" if args.quick else "")
    out_dir = RESULTS / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_csv = pd.read_csv(DEV_RESULTS / "exp07_rossmann_origins.csv")
    ref_csv = ref_csv[ref_csv.model == MODEL].set_index("group")

    frame = E7.rossmann_frame()
    arrays = {"gate_grid": np.asarray(A.GATE_GRID, dtype=float),
              "param_grid_json": np.array(json.dumps(P.param_grid_list(grid), default=str))}
    checks = []
    t0 = time.time()
    for k in range(E7.ROSS_ORIGINS):
        group = f"origin{k}"
        t1 = time.time()
        d, meta = E7.rossmann_origin_dataset(frame, k)
        tr = trace_arlrx(d, KIND, grid)
        fr = d.frame
        val_rows, test_rows = fr.iloc[d.i_train_end:d.i_val_end], fr.iloc[d.i_val_end:]
        day = lambda s: pd.to_datetime(s).to_numpy().astype("datetime64[D]").astype(np.int64)
        row = {"origin": k, **{f"origin_{a}": b for a, b in meta.items()},
               "n_val": len(tr["y_val"]), "n_test": len(tr["y_test"]), "g_best": tr["g_best"],
               "gate_w": tr["w_best"], "resid_val_r2": tr["resid_r2"][tr["g_best"]],
               "test_RMSE_log": rmse(tr["y_test"], tr["test_pred"]),
               "test_RMSE_orig": rmse(np.expm1(tr["y_test"]), np.expm1(tr["test_pred"]))}
        if not args.quick:
            ref_npz = np.load(DEV_RESULTS / "exp07_rossmann_origins_predictions" / f"{group}.npz")
            ref = ref_csv.loc[group]
            for mine, key in ((tr["test_pred"], "test_pred"), (tr["s1_test"], "stage1_test_raw"),
                              (tr["correction_test"], "test_correction"), (tr["val_pred"], "val_pred")):
                saved = ref_npz[f"{E7.VARIANT}|{MODEL}|{key}"]
                m32 = mine.astype(np.float32)
                row[f"sto_{key}_equal"] = bool(m32.shape == saved.shape and np.array_equal(m32, saved))
                row[f"sto_{key}_max_abs_diff"] = (float(np.max(np.abs(m32.astype(float) - saved)))
                                                  if m32.shape == saved.shape else np.inf)
            params_json = json.dumps(tr["grid"][tr["g_best"]], sort_keys=True, default=str)
            row.update({"sto_gate_w_equal": tr["w_best"] == float(ref["gate_w"]),
                        "sto_params_equal": params_json == ref["params"],
                        "sto_resid_r2_abs_diff": abs(row["resid_val_r2"] - float(ref["resid_val_r2"])),
                        "sto_test_rmse_orig_abs_diff": abs(row["test_RMSE_orig"] - float(ref["orig_RMSE"]))})
        row["runtime_min"] = round((time.time() - t1) / 60, 2)
        checks.append(row)
        arrays.update({f"{group}|val_store": val_rows["Store"].to_numpy(np.int64),
                       f"{group}|val_day": day(val_rows[d.date_col]),
                       f"{group}|test_store": test_rows["Store"].to_numpy(np.int64),
                       f"{group}|test_day": day(test_rows[d.date_col])})
        for a in ("y_val", "s1_val", "residual_val", "corrections_val", "resid_r2", "val_rmse",
                  "val_pred", "y_test", "s1_test", "correction_test", "test_pred"):
            arrays[f"{group}|{a}"] = tr[a]
        arrays[f"{group}|g_best"] = np.array(tr["g_best"])
        arrays[f"{group}|w_best"] = np.array(tr["w_best"])
        ok = all(v for c, v in row.items() if c.endswith("_equal"))
        print(f"  {group} w={tr['w_best']:.1f} R2res={row['resid_val_r2']:+.4f} "
              f"checks {'OK' if ok else 'DIFF'} ({row['runtime_min']} min)", flush=True)

    npz_path = out_dir / f"{name}.npz"
    np.savez_compressed(npz_path, **arrays)
    df = pd.DataFrame(checks)
    df.to_csv(out_dir / f"{name}_check.csv", index=False)
    eq = [c for c in df.columns if c.endswith("_equal")]
    n_ok = int(df[eq].all(axis=1).sum()) if eq else len(df)
    meta = {"script": "tools/s1c_trace_rossmann_origins.py", "quick": args.quick,
            "configurations": len(df), "all_checks_passed": n_ok,
            "max_abs_diffs": {c: float(df[c].max()) for c in df.columns if c.endswith("abs_diff")},
            "runtime_min": round((time.time() - t0) / 60, 2),
            "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
            "environment": P.environment_stamp()}
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nAll checks passed: {n_ok}/{len(df)}  ({meta['runtime_min']} min) -> results/stage1/{name}*")
    return 0 if n_ok == len(df) else 1


if __name__ == "__main__":
    raise SystemExit(main())
