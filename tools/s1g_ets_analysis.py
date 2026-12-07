"""Stage 1g (RQ4): does the frozen gating rule still behave when stage one is ETS?

Applies the Stage 1b statistics and rules (tools/s1b_dev_analysis.py, `analyse`) to the
Stage 1f traces (AR-LRX with an ETS first stage, PharmaSales, 32 configurations), and
compares, on the 20 distinct configurations (duplicates as flagged in s1b_units.csv):
  * ETS alone vs linear stage one alone (S1 [linear]);
  * AR-LRX(ETS) under each rule vs ETS alone;
  * AR-LRX(ETS) under the main rule vs AR-LRX(linear) under the scalar gate (dissertation).
Pooled ratios are geometric means of per-configuration RMSE ratios ("gabungan").

Outputs (results/stage1/): s1g_units.csv, s1g_rules.csv, s1g_pooled.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
import s1b_dev_analysis as S1B   # noqa: E402
from sag.gates import predict_at  # noqa: E402
from sag.paths import RESULTS    # noqa: E402

STAGE = RESULTS / "stage1"


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def load(name):
    z = np.load(STAGE / f"{name}.npz")
    grid = z["gate_grid"]
    for key in sorted({k.rsplit("|", 1)[0] for k in z.files if k.count("|") == 3}):
        gran = key.split("|")[0]
        u = {a: z[f"{key}|{a}"] for a in ("y_val", "s1_val", "residual_val", "corrections_val", "resid_r2",
                                          "val_rmse", "y_test", "s1_test", "correction_test", "test_pred")}
        u.update(dataset="PharmaSales", unit=key, group=gran, granularity=gran,
                 g_best=int(z[f"{key}|g_best"]), w_best=float(z[f"{key}|w_best"]), gate_grid=grid,
                 block=7 if gran == "daily" else 4, panel=None, log=False)
        yield u


def gmean_pct(ratios):
    return (float(np.exp(np.mean(np.log(ratios)))) - 1) * 100


def main():
    ets_units = list(load("s1f_trace_pharma_ets"))
    lin_units = {u["unit"]: u for u in load("s1a_trace_pharma")}
    rows = [S1B.analyse(u, np.random.default_rng(S1B.SEED + 5000 + i)) for i, u in enumerate(ets_units)]
    df = pd.DataFrame(rows)
    dup = pd.read_csv(STAGE / "s1b_units.csv").set_index("unit")["duplicate"]
    df["duplicate"] = df.unit.map(dup)
    # cross-model comparisons on the test block
    lin = pd.read_csv(STAGE / "s1b_units.csv").set_index("unit")
    extra = []
    for u in ets_units:
        L = lin_units[u["unit"]]
        y = u["y_test"]
        r_ets = rmse(y, np.maximum(u["s1_test"], 0))
        r_lin_s1 = rmse(y, np.maximum(L["s1_test"], 0))
        r_lin_scalar = rmse(y, L["test_pred"])
        w_main = df.loc[df.unit == u["unit"], "sa_main_w"].item()
        r_ets_main = rmse(y, predict_at(u["s1_test"], u["correction_test"], w_main))
        r_ets_scalar = rmse(y, u["test_pred"])
        extra.append({"unit": u["unit"], "rmse_ets": r_ets, "rmse_lin_s1": r_lin_s1,
                      "rmse_arlrx_lin_scalar": r_lin_scalar, "rmse_arlrx_ets_scalar": r_ets_scalar,
                      "rmse_arlrx_ets_main": r_ets_main})
    df = df.merge(pd.DataFrame(extra), on="unit")
    df.to_csv(STAGE / "s1g_units.csv", index=False)

    rules = []
    for scope, sub in (("all", df), ("distinct", df[~df.duplicate])):
        for gran, g in [("both", sub)] + list(sub.groupby("group")):
            for rule in S1B.RULES:
                chg = g[f"{rule}_chg_vs_s1_pct"]
                rules.append({"scope": scope, "granularity": gran, "rule": rule, "n": len(g),
                              "n_correction_used": int((g[f"{rule}_w"] > 0).sum()),
                              "mean_chg_vs_ets_pct": chg.mean(), "worst_chg_vs_ets_pct": chg.max(),
                              "n_worse_than_ets": int((chg > 1e-12).sum()),
                              "mean_regret_pct": g[f"{rule}_regret_pct"].mean(),
                              "decision_accuracy": g[f"{rule}_correct"].mean() if rule in S1B.ONOFF else np.nan})
    rules = pd.DataFrame(rules)
    rules.to_csv(STAGE / "s1g_rules.csv", index=False)

    pooled = []
    d = df[~df.duplicate]
    for gran, g in [("both", d)] + list(d.groupby("group")):
        pooled.append({"granularity": gran, "n_distinct": len(g),
                       "ets_vs_lin_s1_pct": gmean_pct(g.rmse_ets / g.rmse_lin_s1),
                       "arlrx_ets_main_vs_ets_pct": gmean_pct(g.rmse_arlrx_ets_main / g.rmse_ets),
                       "arlrx_ets_scalar_vs_ets_pct": gmean_pct(g.rmse_arlrx_ets_scalar / g.rmse_ets),
                       "arlrx_ets_main_vs_arlrx_lin_scalar_pct": gmean_pct(g.rmse_arlrx_ets_main / g.rmse_arlrx_lin_scalar),
                       "n_ets_resid_r2_pos": int((g.R2res > 0).sum()),
                       "median_ets_resid_r2": float(g.R2res.median()),
                       "n_main_rule_uses_correction": int((g.sa_main_w > 0).sum())})
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(STAGE / "s1g_pooled.csv", index=False)
    pd.set_option("display.width", 220)
    show = rules[(rules.scope == "distinct") & (rules.granularity == "both") &
                 rules.rule.isin(["scalar", "ungated", "sa_point", "sa_unc_lb_b10", "sa_main", "soft"])]
    print(show.round(3).to_string(index=False))
    print()
    print(pooled.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
