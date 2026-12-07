"""Stage 1c (PharmaSales): validation traces of AR-LRX [linear] at the four rolling
forecast origins of exp07, with identity checks.

The origin datasets are built by `pharma_origin_datasets` of the pinned AR-LRX script
external/arlrx/tools/exp07_rolling_origin.py, called unchanged (test = last 90 days /
13 weeks of the truncated series, validation = the 180 days / 26 weeks before it, lag
count chosen on that origin's training block, seed 42). For every origin and
configuration, `trace_arlrx` is checked against the saved exp07 results:
test prediction, stage-one test prediction, test correction and validation prediction
against exp07_pharma_origins_predictions/origin<k>.npz (float32, exact), and gate weight,
residual R2, test RMSE and hyperparameters against exp07_pharma_origins.csv.

    python tools/s1c_trace_pharma_origins.py            # 4 origins x 32 configurations
    python tools/s1c_trace_pharma_origins.py --quick    # 2 categories, smoke test

Outputs (results/stage1/):
  s1c_trace_pharma_origins.npz          components (not tracked by git)
  s1c_trace_pharma_origins_check.csv    one row per origin and configuration
  s1c_trace_pharma_origins.meta.json    environment, runtime, SHA-256 of the npz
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
from sag.trace import P, trace_arlrx               # noqa: E402

sys.path.insert(0, str(ARLRX / "tools"))
import exp07_rolling_origin as E7                   # noqa: E402

# exp07 reads data/raw/... relative to its ROOT; point it to this repository's
# data/raw (git-ignored copies of the competition data, see data/manifests/)
E7.ROOT = str(RAW.parent.parent)

warnings.filterwarnings("ignore")
MODEL = "AR-LRX [linear]"


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    E7.Ctx.quick = args.quick
    E7.set_seed(42)
    name = "s1c_trace_pharma_origins" + ("_quick" if args.quick else "")
    out_dir = RESULTS / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_csv = pd.read_csv(DEV_RESULTS / "exp07_pharma_origins.csv")
    ref_csv = ref_csv[ref_csv.model == MODEL].set_index(["group", "config"])

    arrays, checks = {}, []
    t0 = time.time()
    for k in range(E7.PH_ORIGINS):
        group = f"origin{k}"
        ref_npz = np.load(DEV_RESULTS / "exp07_pharma_origins_predictions" / f"{group}.npz")
        for (gran, cat, fs), d in E7.pharma_origin_datasets(k).items():
            cfg = f"{gran}|{cat}|{fs}"
            tr = trace_arlrx(d, "linear", P.GRID_XGB_PHARMA)
            ref = ref_csv.loc[(group, cfg)]
            params_json = json.dumps(tr["grid"][tr["g_best"]], sort_keys=True, default=str)
            row = {"origin": k, "granularity": gran, "category": cat, "feature_set": fs,
                   "n_val": len(tr["y_val"]), "n_test": len(tr["y_test"]),
                   "test_start": d.describe()["test_start"], "g_best": tr["g_best"],
                   "gate_w": tr["w_best"], "resid_val_r2": tr["resid_r2"][tr["g_best"]],
                   "test_RMSE": rmse(tr["y_test"], tr["test_pred"])}
            for mine, key in ((tr["test_pred"], "test_pred"), (tr["s1_test"], "stage1_test_raw"),
                              (tr["correction_test"], "test_correction"), (tr["val_pred"], "val_pred")):
                saved = ref_npz[f"{cfg}|{MODEL}|{key}"]
                m32 = mine.astype(np.float32)
                row[f"sto_{key}_equal"] = bool(m32.shape == saved.shape and np.array_equal(m32, saved))
                row[f"sto_{key}_max_abs_diff"] = (float(np.max(np.abs(m32.astype(float) - saved)))
                                                  if m32.shape == saved.shape else np.inf)
            row.update({"sto_gate_w_equal": tr["w_best"] == float(ref["gate_w"]),
                        "sto_params_equal": params_json == ref["params"],
                        "sto_resid_r2_abs_diff": abs(row["resid_val_r2"] - float(ref["resid_val_r2"])),
                        "sto_test_rmse_abs_diff": abs(row["test_RMSE"] - float(ref["test_RMSE"]))})
            checks.append(row)
            key = f"{group}|{cfg}"
            for a in ("y_val", "s1_val", "residual_val", "corrections_val", "resid_r2", "val_rmse",
                      "val_pred", "y_test", "s1_test", "correction_test", "test_pred"):
                arrays[f"{key}|{a}"] = tr[a]
            arrays[f"{key}|g_best"] = np.array(tr["g_best"])
            arrays[f"{key}|w_best"] = np.array(tr["w_best"])
            ok = all(v for c, v in row.items() if c.endswith("_equal"))
            print(f"  {group} {cfg:22s} {'OK' if ok else 'DIFF'} ({(time.time() - t0) / 60:.1f} min)",
                  flush=True)

    arrays["gate_grid"] = np.asarray(E7.A.GATE_GRID, dtype=float)
    arrays["param_grid_json"] = np.array(json.dumps(P.param_grid_list(P.GRID_XGB_PHARMA), default=str))
    npz_path = out_dir / f"{name}.npz"
    np.savez_compressed(npz_path, **arrays)
    df = pd.DataFrame(checks)
    df.to_csv(out_dir / f"{name}_check.csv", index=False)
    eq = [c for c in df.columns if c.endswith("_equal")]
    n_ok = int(df[eq].all(axis=1).sum())
    meta = {"script": "tools/s1c_trace_pharma_origins.py", "quick": args.quick,
            "configurations": len(df), "all_checks_passed": n_ok,
            "per_origin_passed": {int(k): int(g[eq].all(axis=1).sum()) for k, g in df.groupby("origin")},
            "max_abs_diffs": {c: float(df[c].max()) for c in df.columns if c.endswith("abs_diff")},
            "runtime_min": round((time.time() - t0) / 60, 2),
            "npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
            "environment": P.environment_stamp()}
    (out_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nAll checks passed: {n_ok}/{len(df)}  per origin {meta['per_origin_passed']}")
    print(f"Runtime {meta['runtime_min']} min -> results/stage1/{name}*")
    return 0 if n_ok == len(df) else 1


if __name__ == "__main__":
    raise SystemExit(main())
