"""Stage 1b: exploratory analysis of the development group (PharmaSales, Rossmann).

Uses only the validated Stage 1a traces (results/stage1/s1a_trace_*.npz); nothing is
trained. Platform independent (fixed bootstrap seeds).

Per configuration ("unit"):
  * residual signal on validation: R2res of the selected stage-two configuration (as in
    AR-LRX), its uncentred version, the median R2res over the whole hyperparameter grid,
    and a block-bootstrap distribution of R2res (PharmaSales: 7-day blocks daily, 4-week
    blocks weekly; Rossmann: two-dimensional, stores x 7-day blocks), 2,000 replicates;
  * validation gain and test gain of the correction at the selected gate weight w*;
  * test RMSE under each gating rule, change against stage one alone, regret against the
    best gate weight on the test block, and whether the on/off decision matches the
    better of {stage one alone, w*} on the test block.

Gating rules (w used on the test block):
  scalar      w*                                    (AR-LRX, dissertation)
  ungated     1                                     (correction always fully used)
  binary      1 or 0, whichever has lower validation RMSE (K5)
  sa_point    w* if R2res > 0, else 0
  sa_lb       w* if the 5th bootstrap percentile of R2res > 0, else 0   (main rule)
  sa_grid     w* if the median R2res over the grid > 0, else 0           (K10)
  sa_uncent   w* if the uncentred R2res > 0, else 0                       (K10)
  sa_unc_lb   w* if the 5th bootstrap percentile of the uncentred R2res > 0, else 0
  *_b10       the same lower-bound rule, but only when validation holds at least MIN_BLOCKS
              (= 10) bootstrap time blocks; otherwise 0 (too little evidence)
  sa_main     MAIN RULE (frozen, decision log D7-D8): w* if the 10th bootstrap percentile of
              the uncentred R2res > 0 and validation holds >= MIN_BLOCKS blocks, else 0
  soft        w* x share of bootstrap replicates with R2res > 0          (K5)

Outputs (results/stage1/): s1b_units.csv, s1b_rules.csv, s1b_correlations.csv, s1b.meta.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.gates import (bootstrap_r2res_panel, bootstrap_r2res_series, predict_at,  # noqa: E402
                       r2res, r2res_uncentred)
from sag.paths import RESULTS  # noqa: E402

N_BOOT = 2000
SEED = 20261207
STAGE = RESULTS / "stage1"
MIN_BLOCKS = 10
RULES = ["scalar", "ungated", "binary", "sa_point", "sa_lb", "sa_grid", "sa_uncent", "sa_unc_lb",
         "sa_lb_b10", "sa_unc_lb_b10", "sa_main", "soft"]
ONOFF = [r for r in RULES if r != "soft"]


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def load_units():
    z = np.load(STAGE / "s1a_trace_pharma.npz")
    gate_grid = z["gate_grid"]
    keys = sorted({k.rsplit("|", 1)[0] for k in z.files if k.count("|") == 3})
    for key in keys:
        gran, cat, fs = key.split("|")
        u = {k: z[f"{key}|{k}"] for k in ("y_val", "s1_val", "residual_val", "corrections_val",
                                          "resid_r2", "val_rmse", "y_test", "s1_test",
                                          "correction_test", "test_pred")}
        u.update(dataset="PharmaSales", unit=key, granularity=gran, group=f"{gran}",
                 g_best=int(z[f"{key}|g_best"]), w_best=float(z[f"{key}|w_best"]),
                 gate_grid=gate_grid, block=7 if gran == "daily" else 4, panel=None, log=False)
        yield u
    for v in ("V1", "V2", "V3"):
        z = np.load(STAGE / f"s1a_trace_rossmann_{v}.npz")
        for kind in ("linear", "structural", "struct_linear"):
            u = {k: z[f"{kind}|{k}"] for k in ("y_val", "s1_val", "residual_val", "corrections_val",
                                               "resid_r2", "val_rmse", "y_test", "s1_test",
                                               "correction_test", "test_pred")}
            u.update(dataset="Rossmann", unit=f"{v}|{kind}", granularity="daily", group=v,
                     g_best=int(z[f"{kind}|g_best"]), w_best=float(z[f"{kind}|w_best"]),
                     gate_grid=z["gate_grid"], block=7,
                     panel=(z["val_store"], z["val_day"]), log=True)
            yield u


def analyse(u, rng):
    r, C, g = u["residual_val"], u["corrections_val"], u["g_best"]
    c = C[g]
    ws, grid = u["w_best"], u["gate_grid"]
    if u["panel"] is None:
        boot, boot_u = bootstrap_r2res_series(r, c, u["block"], N_BOOT, rng)
    else:
        boot, boot_u = bootstrap_r2res_panel(r, c, u["panel"][0], u["panel"][1], u["block"], N_BOOT, rng)
    r2 = r2res(r, c)
    assert abs(r2 - u["resid_r2"][g]) < 1e-12
    lb, share = float(np.percentile(boot, 5)), float(np.mean(boot > 0))
    if u["panel"] is None:
        n_blocks = int(np.ceil(len(r) / u["block"]))
    else:
        day = u["panel"][1]
        n_blocks = int(np.unique((day - day.min()) // u["block"]).size)
    enough = n_blocks >= MIN_BLOCKS
    r2_grid = float(np.median(u["resid_r2"]))
    r2_unc = r2res_uncentred(r, c)
    lb_u = float(np.percentile(boot_u, 5))
    j0, j1 = 0, len(grid) - 1
    jb = int(np.argmin(np.abs(grid - ws)))
    vr = u["val_rmse"][g]
    w = {"scalar": ws, "ungated": 1.0,
         "binary": 1.0 if vr[j1] < vr[j0] else 0.0,
         "sa_point": ws if r2 > 0 else 0.0, "sa_lb": ws if lb > 0 else 0.0,
         "sa_grid": ws if r2_grid > 0 else 0.0, "sa_uncent": ws if r2_unc > 0 else 0.0,
         "sa_unc_lb": ws if lb_u > 0 else 0.0,
         "sa_lb_b10": ws if (lb > 0 and enough) else 0.0,
         "sa_unc_lb_b10": ws if (lb_u > 0 and enough) else 0.0,
         "sa_main": ws if (float(np.percentile(boot_u, 10)) > 0 and enough) else 0.0,
         "soft": ws * share}
    y, s1, ct = u["y_test"], u["s1_test"], u["correction_test"]
    scales = {"model": (lambda a: a)}
    if u["log"]:
        scales["orig"] = np.expm1
    row = {"dataset": u["dataset"], "unit": u["unit"], "group": u["group"], "n_val": len(r),
           "n_test": len(y), "n_blocks": n_blocks, "w_star": ws, "R2res": r2, "R2res_lb5": lb, "R2res_p95": float(np.percentile(boot, 95)),
           "R2res_share_pos": share, "R2res_grid_median": r2_grid, "R2res_uncentred": r2_unc,
           "R2res_uncentred_lb5": lb_u,
           **{f"R2res_uncentred_p{q}": float(np.percentile(boot_u, q)) for q in (10, 15, 20, 25, 50)},
           **{f"R2res_p{q}": float(np.percentile(boot, q)) for q in (10, 15, 20, 25, 50)},
           "val_gain_pct": (vr[j0] - vr[jb]) / vr[j0] * 100}
    assert abs(vr[jb] - vr.min()) < 1e-12
    for sname, inv in scales.items():
        R = lambda wv: rmse(inv(y), inv(predict_at(s1, ct, wv)))
        test_grid = np.array([R(wv) for wv in grid])
        R0, Rbest = test_grid[0], test_grid.min()
        Rstar = R(ws)
        oracle_use = Rstar < R0
        sfx = "" if sname == "model" else "_orig"
        row[f"test_gain_pct{sfx}"] = (R0 - Rstar) / R0 * 100
        row[f"test_RMSE_s1{sfx}"] = R0
        row[f"oracle_use{sfx}"] = bool(oracle_use)
        for rule in RULES:
            Rr = R(w[rule])
            row[f"{rule}_w"] = w[rule]
            row[f"{rule}_chg_vs_s1_pct{sfx}"] = (Rr - R0) / R0 * 100
            row[f"{rule}_regret_pct{sfx}"] = (Rr - Rbest) / Rbest * 100
            if rule in ONOFF:
                row[f"{rule}_correct{sfx}"] = bool((w[rule] > 0) == oracle_use)
    return row


def mark_duplicates(df, units):
    """PharmaSales: A_lag1 and B_rich are duplicates when their traces are identical."""
    arr = {u["unit"]: u for u in units}
    dup = []
    for _, row in df.iterrows():
        d = False
        if row.dataset == "PharmaSales" and row.unit.endswith("B_rich"):
            a = arr[row.unit.replace("B_rich", "A_lag1")]
            b = arr[row.unit]
            d = all(np.array_equal(a[k], b[k]) for k in ("y_val", "s1_val", "corrections_val", "test_pred"))
        dup.append(d)
    df["duplicate"] = dup
    return df


def summarise(df):
    out = []
    for (ds, scope), sub in [((ds, "all"), g) for ds, g in df.groupby("dataset")] + \
                            [(("PharmaSales", "distinct"), df[(df.dataset == "PharmaSales") & ~df.duplicate])]:
        sfx = "_orig" if ds == "Rossmann" else ""
        for rule in RULES:
            chg = sub[f"{rule}_chg_vs_s1_pct{sfx}"]
            rec = {"dataset": ds, "scope": scope, "rule": rule, "n": len(sub),
                   "n_correction_used": int((sub[f"{rule}_w"] > 0).sum()),
                   "mean_chg_vs_s1_pct": chg.mean(), "worst_chg_vs_s1_pct": chg.max(),
                   "n_worse_than_s1": int((chg > 1e-12).sum()),
                   "mean_regret_pct": sub[f"{rule}_regret_pct{sfx}"].mean(),
                   "max_regret_pct": sub[f"{rule}_regret_pct{sfx}"].max()}
            rec["decision_accuracy"] = (sub[f"{rule}_correct{sfx}"].mean()
                                        if rule in ONOFF else np.nan)
            out.append(rec)
    return pd.DataFrame(out)


def correlations(df):
    out = []
    for ds, g in df.groupby("dataset"):
        for scale in (["", "_orig"] if ds == "Rossmann" else [""]):
            for label, sub in (("all", g), ("gate_open", g[g.w_star > 0]),
                               ("gate_open_lb_pass", g[(g.w_star > 0) & (g.R2res_lb5 > 0)]),
                               ("gate_open_lb_fail", g[(g.w_star > 0) & (g.R2res_lb5 <= 0)]),
                               ("gate_open_unc_lb_pass", g[(g.w_star > 0) & (g.R2res_uncentred_lb5 > 0)]),
                               ("gate_open_unc_lb_fail", g[(g.w_star > 0) & (g.R2res_uncentred_lb5 <= 0)])):
                n = len(sub)
                rr = (float(np.corrcoef(sub.val_gain_pct, sub[f"test_gain_pct{scale}"])[0, 1])
                      if n >= 3 and sub.val_gain_pct.std() > 0 else np.nan)
                out.append({"dataset": ds, "test_scale": scale.strip("_") or "model", "subset": label,
                            "n": n, "pearson_r": rr,
                            "mean_val_gain_pct": sub.val_gain_pct.mean() if n else np.nan,
                            "mean_test_gain_pct": sub[f"test_gain_pct{scale}"].mean() if n else np.nan,
                            "n_test_gain_positive": int((sub[f"test_gain_pct{scale}"] > 0).sum())})
    return pd.DataFrame(out)


def main():
    t0 = time.time()
    units = list(load_units())
    rows = [analyse(u, np.random.default_rng(SEED + i)) for i, u in enumerate(units)]
    df = mark_duplicates(pd.DataFrame(rows), units)
    df.to_csv(STAGE / "s1b_units.csv", index=False)
    rules = summarise(df)
    rules.to_csv(STAGE / "s1b_rules.csv", index=False)
    cor = correlations(df)
    cor.to_csv(STAGE / "s1b_correlations.csv", index=False)
    meta = {"script": "tools/s1b_dev_analysis.py", "n_units": len(df), "n_boot": N_BOOT,
            "seed": SEED, "runtime_min": round((time.time() - t0) / 60, 2), "numpy": np.__version__,
            "inputs": ["s1a_trace_pharma.npz"] + [f"s1a_trace_rossmann_{v}.npz" for v in ("V1", "V2", "V3")]}
    (STAGE / "s1b.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(rules.round(3).to_string(index=False))
    print()
    print(cor.round(3).to_string(index=False))
    print(f"\n{len(df)} units, {meta['runtime_min']} min")


if __name__ == "__main__":
    main()
