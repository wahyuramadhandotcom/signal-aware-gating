"""Stage 1c analysis: stability of gating decisions across the four PharmaSales origins.

Applies the Stage 1b statistics and gating rules (same code, `analyse` in
tools/s1b_dev_analysis.py) to the Stage 1c traces, then measures for each rule
  * performance per origin (change against stage one, regret, decision accuracy);
  * stability: for each configuration, whether the on/off decision is the same at all
    four origins, and the number of decision changes between consecutive origins.

    python tools/s1c_origin_analysis.py            # uses s1c_trace_pharma_origins.npz
    python tools/s1c_origin_analysis.py --quick    # uses the *_quick traces (preview)

Outputs (results/stage1/): s1c_units.csv, s1c_rules_by_origin.csv, s1c_stability.csv, s1c.meta.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import s1b_dev_analysis as S1B   # noqa: E402
from sag.paths import RESULTS    # noqa: E402

STAGE = RESULTS / "stage1"


def load(name):
    z = np.load(STAGE / f"{name}.npz")
    gate_grid = z["gate_grid"]
    keys = sorted({k.rsplit("|", 1)[0] for k in z.files if k.count("|") == 4})
    for key in keys:
        origin, gran, cat, fs = key.split("|")
        u = {a: z[f"{key}|{a}"] for a in ("y_val", "s1_val", "residual_val", "corrections_val",
                                          "resid_r2", "val_rmse", "y_test", "s1_test",
                                          "correction_test", "test_pred")}
        u.update(dataset="PharmaSales", unit=f"{gran}|{cat}|{fs}", group=origin, granularity=gran,
                 g_best=int(z[f"{key}|g_best"]), w_best=float(z[f"{key}|w_best"]),
                 gate_grid=gate_grid, block=7 if gran == "daily" else 4, panel=None, log=False)
        yield u


def load_rossmann(name):
    path = STAGE / f"{name}.npz"
    if not path.exists():
        return
    z = np.load(path)
    for k in range(4):
        g = f"origin{k}"
        u = {a: z[f"{g}|{a}"] for a in ("y_val", "s1_val", "residual_val", "corrections_val",
                                        "resid_r2", "val_rmse", "y_test", "s1_test",
                                        "correction_test", "test_pred")}
        u.update(dataset="Rossmann", unit="V3|struct_linear", group=g, granularity="daily",
                 g_best=int(z[f"{g}|g_best"]), w_best=float(z[f"{g}|w_best"]),
                 gate_grid=z["gate_grid"], block=7, panel=(z[f"{g}|val_store"], z[f"{g}|val_day"]),
                 log=True)
        yield u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    sfx = "_quick" if args.quick else ""
    t0 = time.time()
    units = list(load(f"s1c_trace_pharma_origins{sfx}")) + list(load_rossmann(f"s1c_trace_rossmann_origins{sfx}"))
    rows = [S1B.analyse(u, np.random.default_rng(S1B.SEED + 1000 + i)) for i, u in enumerate(units)]
    df = pd.DataFrame(rows).rename(columns={"group": "origin"})
    df.to_csv(STAGE / f"s1c_units{sfx}.csv", index=False)

    per = []
    for (ds, origin), g in df.groupby(["dataset", "origin"]):
        x = "_orig" if ds == "Rossmann" else ""
        for rule in S1B.RULES:
            chg = g[f"{rule}_chg_vs_s1_pct{x}"]
            per.append({"dataset": ds, "origin": origin, "rule": rule, "n": len(g),
                        "n_correction_used": int((g[f"{rule}_w"] > 0).sum()),
                        "mean_chg_vs_s1_pct": chg.mean(), "worst_chg_vs_s1_pct": chg.max(),
                        "n_worse_than_s1": int((chg > 1e-12).sum()),
                        "mean_regret_pct": g[f"{rule}_regret_pct{x}"].mean(),
                        "decision_accuracy": g[f"{rule}_correct{x}"].mean() if rule in S1B.ONOFF else np.nan})
    per = pd.DataFrame(per)
    per.to_csv(STAGE / f"s1c_rules_by_origin{sfx}.csv", index=False)

    stab = []
    for ds, dd in df.groupby("dataset"):
      x = "_orig" if ds == "Rossmann" else ""
      order = sorted(dd.origin.unique())
      for rule in S1B.RULES:
        use = (dd.pivot(index="unit", columns="origin", values=f"{rule}_w")[order] > 0).astype(int)
        flips = (use.diff(axis=1).iloc[:, 1:] != 0).sum(axis=1)
        allsame = use.nunique(axis=1) == 1
        chg = dd.pivot(index="unit", columns="origin", values=f"{rule}_chg_vs_s1_pct{x}")[order]
        stab.append({"dataset": ds, "rule": rule, "n_units": len(use),
                     "n_used_per_origin": "/".join(str(int(use[o].sum())) for o in order),
                     "share_same_decision_all_origins": float(allsame.mean()),
                     "mean_decision_changes": float(flips.mean()),
                     "pooled_mean_chg_vs_s1_pct": float(chg.values.mean()),
                     "pooled_worst_chg_vs_s1_pct": float(chg.values.max()),
                     "pooled_n_worse_than_s1": int((chg.values > 1e-12).sum()),
                     "pooled_mean_regret_pct": float(dd[f"{rule}_regret_pct{x}"].mean())})
    stab = pd.DataFrame(stab)
    stab.to_csv(STAGE / f"s1c_stability{sfx}.csv", index=False)
    meta = {"script": "tools/s1c_origin_analysis.py", "quick": args.quick, "n_rows": len(df),
            "n_boot": S1B.N_BOOT, "seed_base": S1B.SEED + 1000,
            "runtime_min": round((time.time() - t0) / 60, 2), "numpy": np.__version__}
    (STAGE / f"s1c{sfx}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(stab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
