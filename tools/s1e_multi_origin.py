"""Stage 1e (RQ3): multi-origin gate on the development group.

At forecast origin k (0 = latest, 3 = earliest) the following blocks are already in the
past and may inform the gate weight w:
  * the validation block of origin k and of every earlier origin j > k;
  * the test block of every earlier origin j > k (it ends the day before origin k's test
    block starts, so it lies inside origin k's validation period).
Each block is scored with its own origin's stage-one prediction and stage-two correction
(from the Stage 1c traces), as the ratio RMSE(w) / RMSE(w = 0), so that blocks of
different scale weigh equally. Selection uses the model scale (log1p for Rossmann), as
AR-LRX does; evaluation of Rossmann uses the original scale.

Gates (w applied to origin k's test block with origin k's correction):
  single          w* of origin k (AR-LRX scalar gate; recomputed and checked)
  mo_val_mean     argmin over w of the mean ratio across validation blocks j = k..3
  mo_val_worst    argmin over w of the largest ratio across validation blocks j = k..3
  mo_bt_mean      argmin over w of the mean ratio across origin k's validation block and the
                  test blocks of origins j > k (a rolling backtest)
  main            frozen main rule (decision log D7-D8), single-block w*
  main_mo         main rule decides on/off; when on, w = mo_val_mean
Origin 3 has no earlier origin, so every multi-origin gate equals `single` there; summaries
are given for origins 0-2 and for all four.

Outputs (results/stage1/): s1e_units.csv, s1e_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.gates import predict_at  # noqa: E402
from sag.paths import RESULTS     # noqa: E402

STAGE = RESULTS / "stage1"
GATES = ["single", "mo_val_mean", "mo_val_worst", "mo_bt_mean", "main", "main_mo"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def load():
    """{(dataset, unit): {k: components}}"""
    out = {}
    z = np.load(STAGE / "s1c_trace_pharma_origins.npz")
    grid = z["gate_grid"]
    for key in sorted({k.rsplit("|", 1)[0] for k in z.files if k.count("|") == 4}):
        origin, gran, cat, fs = key.split("|")
        c = {a: z[f"{key}|{a}"] for a in ("y_val", "s1_val", "corrections_val", "y_test", "s1_test",
                                          "correction_test", "val_rmse")}
        c.update(g=int(z[f"{key}|g_best"]), w=float(z[f"{key}|w_best"]), log=False)
        out.setdefault(("PharmaSales", f"{gran}|{cat}|{fs}"), {})[int(origin[-1])] = c
    z = np.load(STAGE / "s1c_trace_rossmann_origins.npz")
    for k in range(4):
        g = f"origin{k}"
        c = {a: z[f"{g}|{a}"] for a in ("y_val", "s1_val", "corrections_val", "y_test", "s1_test",
                                        "correction_test", "val_rmse")}
        c.update(g=int(z[f"{g}|g_best"]), w=float(z[f"{g}|w_best"]), log=True)
        out.setdefault(("Rossmann", "V3|struct_linear"), {})[k] = c
    return out, grid


def ratio_curve(y, s1, corr, grid):
    r = np.array([rmse(y, predict_at(s1, corr, w)) for w in grid])
    return r / r[0]


def main():
    units, grid = load()
    main_w = pd.read_csv(STAGE / "s1c_units.csv").set_index(["dataset", "unit", "origin"])["sa_main_w"]
    rows = []
    for (ds, unit), comp in units.items():
        for k in range(4):
            ck = comp[k]
            val = [ratio_curve(comp[j]["y_val"], comp[j]["s1_val"], comp[j]["corrections_val"][comp[j]["g"]], grid)
                   for j in range(k, 4)]
            past_test = [ratio_curve(comp[j]["y_test"], comp[j]["s1_test"], comp[j]["correction_test"], grid)
                         for j in range(k + 1, 4)]
            w_single = float(grid[int(np.argmin(val[0]))])
            assert np.isclose(w_single, ck["w"]), (ds, unit, k, w_single, ck["w"])
            w_main = float(main_w.loc[(ds, unit, f"origin{k}")])
            w = {"single": w_single,
                 "mo_val_mean": float(grid[int(np.argmin(np.mean(val, axis=0)))]),
                 "mo_val_worst": float(grid[int(np.argmin(np.max(val, axis=0)))]),
                 "mo_bt_mean": float(grid[int(np.argmin(np.mean([val[0]] + past_test, axis=0)))]),
                 "main": w_main}
            w["main_mo"] = w["mo_val_mean"] if w_main > 0 else 0.0
            inv = np.expm1 if ck["log"] else (lambda a: a)
            y = inv(ck["y_test"])
            R = lambda wv: rmse(y, inv(predict_at(ck["s1_test"], ck["correction_test"], wv)))
            test_curve = np.array([R(wv) for wv in grid])
            R0, Rbest = test_curve[0], test_curve.min()
            row = {"dataset": ds, "unit": unit, "origin": k, "n_val_blocks_used": 4 - k,
                   "n_past_test_blocks": 3 - k}
            for gname, wv in w.items():
                Rg = R(wv)
                row[f"{gname}_w"] = wv
                row[f"{gname}_chg_vs_s1_pct"] = (Rg - R0) / R0 * 100
                row[f"{gname}_regret_pct"] = (Rg - Rbest) / Rbest * 100
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(STAGE / "s1e_units.csv", index=False)

    summ = []
    for ds, dd in df.groupby("dataset"):
        for scope, sub in (("origins 0-2", dd[dd.origin < 3]), ("all origins", dd)):
            for gname in GATES:
                chg = sub[f"{gname}_chg_vs_s1_pct"]
                piv = dd.pivot(index="unit", columns="origin", values=f"{gname}_w")
                piv = piv[[o for o in sorted(piv.columns) if (scope == "all origins" or o < 3)]]
                summ.append({"dataset": ds, "scope": scope, "gate": gname, "n": len(sub),
                             "n_correction_used": int((sub[f"{gname}_w"] > 0).sum()),
                             "mean_chg_vs_s1_pct": chg.mean(), "worst_chg_vs_s1_pct": chg.max(),
                             "n_worse_than_s1": int((chg > 1e-12).sum()),
                             "mean_regret_pct": sub[f"{gname}_regret_pct"].mean(),
                             "share_same_onoff_all_origins": float(((piv > 0).nunique(axis=1) == 1).mean()),
                             "mean_sd_w_across_origins": float(piv.std(axis=1, ddof=0).mean())})
    summ = pd.DataFrame(summ)
    summ.to_csv(STAGE / "s1e_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
