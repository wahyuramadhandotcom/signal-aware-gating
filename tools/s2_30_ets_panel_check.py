"""Checks of the panel ETS first stage (`sag.ets_panel`) before any confirmatory run.

No M5 or Favorita data are used here. Three parts:

  A. Synthetic panel (5 series, 500 days) with a late-starting series, a series with a
     short training block (SES only, no stage-two rows) and a series that must be
     excluded. Checks: (1) the panel result for a full-length series equals ETS fitted on
     that series alone (exp14 functions, `sag.ets_stage1.forward_residual_stage1`);
     (2) burn-in, short-window and exclusion counts equal the values derived by hand;
     (3) leakage: perturbing one test-block value changes nothing on earlier days,
     perturbing one validation-block value leaves the phase-1 stage-two training data
     and all earlier validation days unchanged; no other series is affected.
  B. Equivalence with the single-series version on the 16 daily PharmaSales
     configurations (development data): `trace_arlrx_ets_panel` with one series must give
     arrays identical to `sag.ets_stage1.trace_arlrx_ets` in the same environment. Only
     identity is reported; no accuracy figure is printed.

    python tools/s2_30_ets_panel_check.py              # A and B
    python tools/s2_30_ets_panel_check.py --part A     # synthetic only (about 1 min)

Output: results/stage2/ets_panel_check.json (or --out-dir)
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
from sag import ets_panel as EP                                  # noqa: E402
from sag.ets_stage1 import E14, P, SES, forward_residual_stage1, trace_arlrx_ets  # noqa: E402
from sag.paths import RAW, RESULTS                               # noqa: E402

warnings.filterwarnings("ignore")
SMALL_GRID = {"n_estimators": [60], "max_depth": [3, 4], "learning_rate": [0.1],
              "subsample": [0.8], "colsample_bytree": [0.8], "max_bin": [256]}
DAY_TR, DAY_VA, N_DAYS = 350, 425, 500
STARTS = {0: 0, 1: 0, 2: 120, 3: 330, 4: 345}


def synthetic_panel(seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for s, start in STARTS.items():
        t = np.arange(start, N_DAYS)
        y = (5.0 + 0.3 * s + 0.002 * t + 0.25 * np.sin(2 * np.pi * t / 7 + s)
             + 0.10 * np.sin(2 * np.pi * t / 91) + rng.normal(0, 0.08 + 0.02 * s, len(t)))
        rows.append(pd.DataFrame({"day": t, "series": s, "y": y}))
    df = pd.concat(rows).sort_values(["day", "series"]).reset_index(drop=True)
    return df


def features(df):
    lag = df.groupby("series")["y"].shift(1)
    lag = lag.fillna(df["y"])
    return np.column_stack([df["day"] % 7, df["series"], lag]).astype(float)


def run_panel(df, **kw):
    i_tr = int((df.day < DAY_TR).sum())
    i_va = int((df.day < DAY_VA).sum())
    return EP.trace_arlrx_ets_panel(features(df), df.y.to_numpy(), df.day.to_numpy(),
                                    df.series.to_numpy(), i_tr, i_va, SMALL_GRID, **kw), i_tr, i_va


def part_a():
    res = {}
    df = synthetic_panel()
    tr, i_tr, i_va = run_panel(df)
    tab = tr["series_table"].set_index("series")

    # (1) full-length series 0 against ETS on that series alone
    y0 = df.loc[df.series == 0, "y"].to_numpy()
    best, best_r, best_p = None, np.inf, None
    for spec in E14.SPECS:
        p, _ = E14.ets_one_step(y0, DAY_TR, DAY_VA, spec, 7)
        r = float(np.sqrt(np.mean((y0[DAY_TR:DAY_VA] - p) ** 2)))
        if r < best_r:
            best, best_r, best_p = spec, r, p
    te0, _ = E14.ets_one_step(y0, DAY_VA, N_DAYS, best, 7)
    st, fw, _ = forward_residual_stage1(y0, DAY_TR, best, 7, EP.N_FOLDS)
    st2, fw2, _ = forward_residual_stage1(y0, DAY_VA, best, 7, EP.N_FOLDS)
    pos0 = np.flatnonzero(df.series.to_numpy() == 0)
    m_val = tr["series_val"] == 0
    m_te = tr["series_test"] == 0
    res["A1_series0_equals_single_series"] = bool(
        tab.loc[0, "spec"] == EP._spec_json(best)
        and np.array_equal(tr["s1_val"][m_val], best_p)
        and np.array_equal(tr["s1_test"][m_te], te0)
        and np.array_equal(tr["s1_train_fwd"][pos0[:DAY_TR]][st:], fw)
        and np.all(np.isnan(tr["s1_train_fwd"][pos0[:st]]))
        and np.array_equal(tr["s1_trainval_fwd"][pos0[:DAY_VA]][st2:], fw2))

    # (2) counts derived by hand (see module docstring and comments)
    sp2_non_ses = int(tab.loc[2, "spec"] != EP._spec_json(SES))
    expect = {
        (0, "tr_burn_in_rows"): 70, (0, "tv_burn_in_rows"): 85,
        (2, "tr_late_start_rows"): 20, (2, "tr_short_window_folds"): sp2_non_ses,
        (2, "tv_late_start_rows"): 50, (2, "tv_short_window_folds"): sp2_non_ses,
        (3, "tr_late_start_rows"): 20, (3, "tv_late_start_rows"): 95,
    }
    got = {f"series{s}.{c}": int(tab.loc[s, c]) for (s, c) in expect}
    ok_counts = all(int(tab.loc[s, c]) == v for (s, c), v in expect.items())
    ok_status = (tab.loc[3, "status"] == "ok" and bool(tab.loc[3, "ses_only"])
                 and tab.loc[3, "spec"] == EP._spec_json(SES)
                 and tab.loc[4, "status"] == "excluded_short_train")
    sm = tr["ets_summary"]
    ok_rows = (sm["s2_train_rows"] == 280 + 280 + 210 and sm["s2_trainval_rows"] == 340 + 340 + 255
               and sm["val_rows"] == 4 * 75 and sm["test_rows"] == 4 * 75
               and len(tr["y_val"]) == 300 and 4 not in set(tr["series_val"]))
    res["A2_counts_as_derived"] = bool(ok_counts and ok_status and ok_rows)
    res["A2_detail"] = {**got, "series3_status": tab.loc[3, "status"], "series4_status": tab.loc[4, "status"],
                        "s2_train_rows": sm["s2_train_rows"], "s2_trainval_rows": sm["s2_trainval_rows"]}

    # (3a) leakage: perturb series 0 on test day t
    t = 450
    dfp = df.copy()
    dfp.loc[(dfp.series == 0) & (dfp.day == t), "y"] += 3.0
    trp, _, _ = run_panel(dfp)
    same_phase1 = all(np.array_equal(tr[k], trp[k], equal_nan=True) for k in
                      ("s1_val", "corrections_val", "val_rmse", "s1_train_fwd", "s1_trainval_fwd"))
    same_phase1 = same_phase1 and tr["g_best"] == trp["g_best"] and tr["w_best"] == trp["w_best"]
    early = tr["days_test"] <= t
    other = tr["series_test"] != 0
    res["A3a_test_perturbation_no_leak"] = bool(
        same_phase1
        and np.array_equal(tr["s1_test"][early], trp["s1_test"][early])
        and np.array_equal(tr["test_pred"][early], trp["test_pred"][early])
        and np.array_equal(tr["s1_test"][other], trp["s1_test"][other])
        and not np.array_equal(tr["s1_test"][(tr["series_test"] == 0) & (tr["days_test"] == t + 1)],
                               trp["s1_test"][(trp["series_test"] == 0) & (trp["days_test"] == t + 1)]))

    # (3b) leakage: perturb series 0 on validation day v
    v = 400
    dfv = df.copy()
    dfv.loc[(dfv.series == 0) & (dfv.day == v), "y"] += 3.0
    trv, _, _ = run_panel(dfv)
    early_v = tr["days_val"] <= v
    other_v = tr["series_val"] != 0
    res["A3b_validation_perturbation_no_leak"] = bool(
        np.array_equal(tr["s1_train_fwd"], trv["s1_train_fwd"], equal_nan=True)
        and np.array_equal(tr["s1_val"][early_v], trv["s1_val"][early_v])
        and np.array_equal(tr["s1_val"][other_v], trv["s1_val"][other_v])
        and np.array_equal(tr["corrections_val"][:, early_v], trv["corrections_val"][:, early_v]))

    # (4) parallel run gives identical arrays
    trj, _, _ = run_panel(df, n_jobs=2)
    res["A4_parallel_identical"] = bool(all(np.array_equal(tr[k], trj[k], equal_nan=True) for k in
                                            ("s1_val", "s1_test", "s1_train_fwd", "corrections_val", "test_pred")))
    return res


PHARMA_CATS = ["M01AB", "M01AE", "N02BA", "N02BE", "N05B", "N05C", "R03", "R06"]


def part_b(cats=PHARMA_CATS):
    raw = pd.read_csv(RAW / "pharma-sales/salesdaily.csv")
    keys = ("s1_val", "residual_val", "corrections_val", "resid_r2", "val_rmse", "val_pred",
            "s1_test", "correction_test", "test_pred")
    rows = []
    for cat in cats:
        for fs in P.FEATURE_SETS:
            d = P.build_pharma_dataset(raw, cat, fs, seasonal_period=7, lag_rule="pacf_train")
            a = trace_arlrx_ets(d, 7, P.GRID_XGB_PHARMA)
            n = len(d.y)
            b = EP.trace_arlrx_ets_panel(d.X, d.y, np.arange(n), np.zeros(n, int), d.i_train_end,
                                         d.i_val_end, P.GRID_XGB_PHARMA, sp=7)
            same = {k: bool(np.array_equal(a[k], b[k])) for k in keys}
            same["g_w"] = a["g_best"] == b["g_best"] and a["w_best"] == b["w_best"]
            same["spec"] = a["ets_spec"] == b["series_table"].spec.iloc[0]
            rows.append({"category": cat, "feature_set": fs, "identical": all(same.values()),
                         **{f"eq_{k}": v for k, v in same.items()}})
            print(f"  daily {cat:6s} {fs:7s} identical={rows[-1]['identical']}", flush=True)
    df = pd.DataFrame(rows)
    return {"B_pharma_daily_identical": f"{int(df.identical.sum())}/{len(df)}",
            "B_all_identical": bool(df.identical.all()),
            "B_failed": df.loc[~df.identical, ["category", "feature_set"]].to_dict("records")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B", "all"], default="all")
    ap.add_argument("--cats", default=",".join(PHARMA_CATS),
                    help="part B categories (default: all 8; a subset only for split runs)")
    ap.add_argument("--out-dir", default=str(RESULTS / "stage2"))
    args = ap.parse_args()
    P.set_global_seed()
    out = {"script": "tools/s2_30_ets_panel_check.py", "constants":
           {"MIN_FIT": EP.MIN_FIT, "MIN_SEASONAL_FIT": EP.MIN_SEASONAL_FIT, "N_FOLDS": EP.N_FOLDS}}
    t0 = time.time()
    if args.part in ("A", "all"):
        out["A"] = part_a()
        print("A:", json.dumps(out["A"], indent=1), flush=True)
    if args.part in ("B", "all"):
        out["B"] = part_b(args.cats.split(","))
        print("B:", json.dumps(out["B"]), flush=True)
    flags = [v for p in ("A", "B") if p in out for k, v in out[p].items() if isinstance(v, bool)]
    out["all_passed"] = bool(all(flags))
    out["runtime_min"] = round((time.time() - t0) / 60, 2)
    out["environment"] = P.environment_stamp()
    od = Path(args.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "ets_panel_check.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(f"\nall passed: {out['all_passed']}  ({out['runtime_min']} min) -> {od / 'ets_panel_check.json'}")
    return 0 if out["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
