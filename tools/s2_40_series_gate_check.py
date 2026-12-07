"""Checks of the per-series gate code (`src/sag/series_gate.py`; plan section 1J step 2, D24).

A. Development identity, single series: on the 32 PharmaSales configurations of Stage 1a,
   `decide_one` (one series, blocks of 7 days daily / 4 weeks weekly, seed as Stage 1b)
   reproduces every quantity of `results/stage1/s1b_units.csv` that both compute.
B. Development identity, panel level: on the 9 Rossmann configurations, `panel_decision`
   reproduces the Rossmann rows of `s1b_units.csv` on both scales.
C. Synthetic panel (5 series, non-contiguous codes, one late-starting series, one with a
   zero-variance residual, one gap day in training):
   C1 each series alone gives the same row as inside the panel;
   C2 shuffling the rows gives an identical table;
   C3 changing test values of one series changes no decision and no other series;
   C4 changing validation values of one series changes no other series;
   C5 one series recomputed by hand (w*, blocks, bootstrap percentile, decisions, test
      outcomes on the original scale);
   C6 expected decisions (strong signal on, noise off, too few blocks off, zero variance off);
   C7 naive scale by hand (differences across a gap day are not used; a constant training
      block gives an undefined scale);
   C8 common series across first stages, and the row-mismatch error;
   C9 panel decision runs and rejects an inconsistent w_best;
   C10 rule summary counts;
   C11 a series with test rows only (store opening in the test block) is excluded and
       listed, and every other series is unchanged.
D. Runtime of the per-series code on a real panel: Rossmann V3 (development data), no
   accuracy printed.

    python tools/s2_40_series_gate_check.py

Output: results/stage2/series_gate_check.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sag import series_gate as SG                                   # noqa: E402
from sag.gates import r2res_uncentred                               # noqa: E402
from sag.paths import RESULTS                                       # noqa: E402
import s1b_dev_analysis as S1B                                      # noqa: E402

TOL = 1e-9
RES = {}

# columns compared with Stage 1b: series_gate name -> s1b name
STATS = {"n_blocks": "n_blocks", "w_star": "w_star", "R2c": "R2res", "R2c_p5": "R2res_lb5",
         "R2c_p10": "R2res_p10", "R2c_grid_median": "R2res_grid_median", "R2c_share_pos": "R2res_share_pos",
         "R2u": "R2res_uncentred", "R2u_p5": "R2res_uncentred_lb5", "R2u_p10": "R2res_uncentred_p10",
         "R2u_p20": "R2res_uncentred_p20", "val_gain_pct": "val_gain_pct"}
RULE_MAP = {r: r for r in ("scalar", "ungated", "binary", "sa_point", "sa_lb", "sa_grid",
                           "sa_uncent", "sa_unc_lb", "sa_main")}
RULE_MAP["sens_p5"] = "sa_unc_lb_b10"


def compare(mine: dict, ref: pd.Series, sfxs) -> list:
    bad = []

    def eq(a, b, name):
        if isinstance(b, (bool, np.bool_)) or isinstance(a, (bool, np.bool_)):
            ok = bool(a) == bool(b)
        else:
            ok = (np.isnan(a) and np.isnan(b)) or abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(b)))
        if not ok:
            bad.append((name, a, b))
    for k, kr in STATS.items():
        eq(mine[k], ref[kr], k)
    eq(mine["w_star"] * mine["R2c_share_pos"], ref["soft_w"], "soft_w(centred share, as Stage 1b)")
    for sfx in sfxs:
        eq(mine[f"test_gain_pct{sfx}"], ref[f"test_gain_pct{sfx}"], f"test_gain_pct{sfx}")
        eq(mine[f"test_rmse_s1{sfx}"], ref[f"test_RMSE_s1{sfx}"], f"test_rmse_s1{sfx}")
        eq(mine[f"oracle_use{sfx}"], ref[f"oracle_use{sfx}"], f"oracle_use{sfx}")
        for r, rr in RULE_MAP.items():
            eq(mine[f"{r}_w"], ref[f"{rr}_w"], f"{r}_w")
            eq(mine[f"{r}_chg_vs_s1_pct{sfx}"], ref[f"{rr}_chg_vs_s1_pct{sfx}"], f"{r}_chg{sfx}")
            eq(mine[f"{r}_regret_pct{sfx}"], ref[f"{rr}_regret_pct{sfx}"], f"{r}_regret{sfx}")
            eq(mine[f"{r}_correct{sfx}"], ref[f"{rr}_correct{sfx}"], f"{r}_correct{sfx}")
    return bad


# --------------------------------------------------------------------------- A and B
def check_development():
    ref = pd.read_csv(RESULTS / "stage1" / "s1b_units.csv").set_index("unit")
    units = list(S1B.load_units())
    nA = nB = 0
    badA, badB = [], []
    for i, u in enumerate(units):
        seed = S1B.SEED + i
        if u["panel"] is None:
            n = len(u["y_val"])
            row = SG.decide_one(u["y_val"], u["s1_val"], u["corrections_val"], u["g_best"], np.arange(n), 0,
                                u["y_test"], u["s1_test"], u["correction_test"], u["gate_grid"],
                                seed=seed, w_panel=u["w_best"], inverse=None, block=u["block"])
            assert abs(row["w_star"] - u["w_best"]) < 1e-12
            b = compare(row, ref.loc[u["unit"]], [""])
            badA += [(u["unit"],) + x for x in b]
            nA += 1
        else:
            tr = {k: u[k] for k in ("y_val", "s1_val", "corrections_val", "resid_r2", "val_rmse", "y_test",
                                    "s1_test", "correction_test", "g_best", "w_best", "gate_grid")}
            tr["series_val"], tr["days_val"] = u["panel"]
            row = SG.panel_decision(tr, inverse=np.expm1, seed=seed, block=7)
            b = compare(row, ref.loc[u["unit"]], ["", "_orig"])
            badB += [(u["unit"],) + x for x in b]
            nB += 1
    RES["A_pharma_single_series_identity"] = {"n_units": nA, "n_mismatches": len(badA),
                                              "first_mismatches": [list(map(str, x)) for x in badA[:5]],
                                              "passed": nA == 32 and not badA}
    RES["B_rossmann_panel_identity"] = {"n_units": nB, "n_mismatches": len(badB),
                                        "first_mismatches": [list(map(str, x)) for x in badB[:5]],
                                        "passed": nB == 9 and not badB}


# ------------------------------------------------------------------------------- C
CODES = [3, 7, 11, 20, 25]
DV0, NV, NT = 1000, 91, 42             # validation days 1000..1090 (13 blocks), test 1091..1132
LATE = 20                              # starts on day 1030 -> 61 days -> 9 blocks
GRID = np.round(np.linspace(0, 1, 11), 3)


def synthetic(seed=7):
    rng = np.random.default_rng(seed)
    G = 3
    rows_v, rows_t = [], []
    for s in CODES:
        dv = np.arange(DV0 + (30 if s == LATE else 0), DV0 + NV)
        dt = np.arange(DV0 + NV, DV0 + NV + NT)
        for d, rows in ((dv, rows_v), (dt, rows_t)):
            n = len(d)
            s1 = 4.0 + 0.5 * np.sin(d / 3.0) + 0.1 * (s % 5)
            sig = 0.4 * np.sin(d / 2.0 + s) + 0.2 * np.cos(d / 5.0)
            if s == 25:
                r = np.full(n, 0.3)                      # zero-variance residual
            else:
                r = sig + 0.05 * rng.standard_normal(n)
            y = s1 + r
            if s in (3, LATE):
                c_true = sig                               # strong signal
            elif s == 11:
                c_true = 0.6 * sig
            elif s == 7:
                c_true = 0.3 * rng.standard_normal(n)      # pure noise
            else:
                c_true = 0.1 * rng.standard_normal(n)
            Cg = np.stack([c_true * (1 + 0.1 * g) + 0.01 * g for g in range(G)])
            for k in range(n):
                rows.append((int(d[k]), s, y[k], s1[k], Cg[:, k]))
    def pack(rows):
        rows.sort(key=lambda x: (x[0], x[1]))
        return (np.array([x[0] for x in rows], np.int64), np.array([x[1] for x in rows], np.int64),
                np.array([x[2] for x in rows]), np.array([x[3] for x in rows]),
                np.stack([x[4] for x in rows], axis=1))
    dv, sv, yv, s1v, Cv = pack(rows_v)
    dt, st, yt, s1t, Ct = pack(rows_t)
    # panel selection exactly as run_arlrx (strict <, g then w)
    val_rmse = np.empty((G, len(GRID)))
    best = (np.inf, None, None)
    for g in range(G):
        for j, w in enumerate(GRID):
            v = SG._rmse(yv, np.maximum(s1v + w * Cv[g], 0))
            val_rmse[g, j] = v
            if v < best[0]:
                best = (v, g, float(w))
    r = yv - s1v
    resid_r2 = np.array([1 - np.sum((r - Cv[g]) ** 2) / np.sum((r - r.mean()) ** 2) for g in range(G)])
    return {"gate_grid": GRID, "g_best": best[1], "w_best": best[2], "val_rmse": val_rmse, "resid_r2": resid_r2,
            "y_val": yv, "s1_val": s1v, "residual_val": r, "corrections_val": Cv, "series_val": sv, "days_val": dv,
            "y_test": yt, "s1_test": s1t, "correction_test": Ct[best[1]], "series_test": st, "days_test": dt}


def subset(tr, keep_v, keep_t):
    out = dict(tr)
    for k in ("y_val", "s1_val", "residual_val", "series_val", "days_val"):
        out[k] = tr[k][keep_v]
    out["corrections_val"] = tr["corrections_val"][:, keep_v]
    for k in ("y_test", "s1_test", "correction_test", "series_test", "days_test"):
        out[k] = tr[k][keep_t]
    return out


def frames_equal(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    return list(a.columns) == list(b.columns) and a.equals(b)


def check_synthetic():
    tr = synthetic()
    full = SG.series_decisions(tr)
    c = {}
    # C1
    ok = True
    for s in CODES:
        one = SG.series_decisions(subset(tr, tr["series_val"] == s, tr["series_test"] == s))
        # t0 differs when the series starts late: compare with the panel's t0 by construction
        if s == LATE:
            continue
        ok &= frames_equal(one, full[full.series == s])
    # the late series alone has t0 = its own first day; its blocks coincide with the panel's
    # only if (first day - DV0) is a multiple of 7: 30 is not, so check it with explicit t0
    m = tr["series_val"] == LATE
    mt = tr["series_test"] == LATE
    rl = SG.decide_one(tr["y_val"][m], tr["s1_val"][m], tr["corrections_val"][:, m], tr["g_best"],
                       tr["days_val"][m], DV0, tr["y_test"][mt], tr["s1_test"][mt], tr["correction_test"][mt],
                       GRID, seed=SG.SEED + LATE, w_panel=tr["w_best"], inverse=np.expm1)
    ok &= all((rl[k] == full.loc[full.series == LATE, k].iloc[0]) or
              (pd.isna(rl[k]) and pd.isna(full.loc[full.series == LATE, k].iloc[0])) for k in rl)
    c["C1_series_alone_equals_panel"] = bool(ok)
    # C2
    rng = np.random.default_rng(1)
    pv, pt = rng.permutation(len(tr["y_val"])), rng.permutation(len(tr["y_test"]))
    c["C2_row_order_invariant"] = frames_equal(SG.series_decisions(subset(tr, pv, pt)), full)
    # C3
    t3 = dict(tr)
    t3["y_test"] = tr["y_test"] + np.where(tr["series_test"] == 7, 1.5, 0.0)
    f3 = SG.series_decisions(t3)
    dec_cols = [k for k in full.columns if k.endswith("_w") or k.startswith(("R2", "w_star", "n_blocks", "val_"))]
    c["C3_test_values_change_no_decision"] = bool(full[dec_cols].equals(f3[dec_cols]))
    c["C3_test_values_change_no_other_series"] = frames_equal(full[full.series != 7], f3[f3.series != 7])
    c["C3_changed_series_outcomes_differ"] = not frames_equal(full[full.series == 7], f3[f3.series == 7])
    # C4
    t4 = dict(tr)
    t4["y_val"] = tr["y_val"] + np.where(tr["series_val"] == 7, 0.7, 0.0)
    f4 = SG.series_decisions(t4)
    c["C4_val_values_change_no_other_series"] = frames_equal(full[full.series != 7], f4[f4.series != 7])
    # C5 hand computation for series 11
    s = 11
    m, mt = tr["series_val"] == s, tr["series_test"] == s
    y, s1, cc = tr["y_val"][m], tr["s1_val"][m], tr["corrections_val"][tr["g_best"]][m]
    d = tr["days_val"][m]
    vr = []
    for w in GRID:
        e = [(y[k] - max(s1[k] + w * cc[k], 0.0)) ** 2 for k in range(len(y))]
        vr.append(np.sqrt(sum(e) / len(e)))
    jw = min(range(len(GRID)), key=lambda j: (vr[j], j))
    ws = float(GRID[jw])
    blocks = sorted({(int(x) - DV0) // 7 for x in d})
    B = len(blocks)
    lab = np.array([blocks.index((int(x) - DV0) // 7) for x in d])
    r = y - s1
    counts = np.random.default_rng(SG.SEED + s).multinomial(B, [1.0 / B] * B, size=SG.N_BOOT)
    reps = []
    for cnt in counts:
        num = sum(cnt[lab[k]] * (r[k] - cc[k]) ** 2 for k in range(len(r)))
        den = sum(cnt[lab[k]] * r[k] ** 2 for k in range(len(r)))
        reps.append(1 - num / den)
    p10 = float(np.percentile(reps, 10))
    main_w = ws if (p10 > 0 and B >= 10) else 0.0
    yt, s1t, ct = tr["y_test"][mt], tr["s1_test"][mt], tr["correction_test"][mt]
    R = lambda w: float(np.sqrt(np.mean((np.expm1(yt) - np.expm1(np.maximum(s1t + w * ct, 0))) ** 2)))  # noqa: E731
    Rg = [R(w) for w in GRID]
    row = full[full.series == s].iloc[0]
    hand = {"w_star": ws, "n_blocks": B, "R2u_p10": p10, "R2u": r2res_uncentred(r, cc), "sa_main_w": main_w,
            "test_rmse_s1_orig": Rg[0], "test_rmse_best_orig": min(Rg),
            "sa_main_chg_vs_s1_pct_orig": (R(main_w) - Rg[0]) / Rg[0] * 100,
            "sa_main_regret_pct_orig": (R(main_w) - min(Rg)) / min(Rg) * 100,
            "sa_main_correct_orig": (main_w > 0) == (R(ws) < Rg[0])}
    c5 = {k: (bool(v == row[k]) if isinstance(v, (bool, np.bool_)) else bool(abs(v - row[k]) < 1e-10))
          for k, v in hand.items()}
    c["C5_hand_computation"] = all(c5.values())
    c["C5_detail"] = c5
    # C6
    by = full.set_index("series")
    c6 = {"strong_signal_main_on(3)": by.loc[3, "sa_main_w"] > 0,
          "noise_main_off(7)": by.loc[7, "sa_main_w"] == 0,
          "late_series_has_9_blocks(20)": by.loc[LATE, "n_blocks"] == 9,
          "late_series_main_off_by_blocks(20)": (by.loc[LATE, "sa_main_w"] == 0) and (by.loc[LATE, "R2u_p10"] > 0),
          "late_series_on_with_8_blocks(20)": by.loc[LATE, "sens_b8_w"] > 0,
          "zero_variance_flagged(25)": bool(by.loc[25, "zero_var_residual"]),
          "zero_variance_centred_R2_undefined(25)": all(pd.isna(by.loc[25, k]) for k in
                                                        ("R2c", "R2c_p5", "R2c_p10", "R2c_grid_median", "R2c_share_pos")),
          "zero_variance_centred_rules_off(25)": all(by.loc[25, f"{r}_w"] == 0 for r in
                                                     ("sa_point", "sa_lb", "sa_grid", "sens_centred")),
          "zero_variance_uncentred_defined(25)": bool(np.isfinite(by.loc[25, "R2u"])),
          "nonconstant_not_flagged": int(full.zero_var_residual.sum()) == 1}
    c["C6_expected_decisions"] = all(bool(v) for v in c6.values())
    c["C6_detail"] = {k: bool(v) for k, v in c6.items()}
    # C7
    yy = np.log1p(np.array([1.0, 3.0, 6.0, 2.0, 2.0, 5.0]))
    ss = np.array([1, 1, 1, 2, 2, 2])
    dd = np.array([10, 11, 13, 10, 11, 12])          # series 1 has a gap between day 11 and 13
    ns = SG.naive_scales(yy, ss, dd)
    zs = SG.naive_scales(np.log1p(np.zeros(4)), np.array([5, 5, 5, 5]), np.array([1, 2, 3, 4]))
    c["C7_naive_scale_by_hand"] = bool(abs(ns[1] - 2.0) < 1e-12 and abs(ns[2] - np.sqrt((0 + 9) / 2)) < 1e-12
                                       and np.isnan(zs[5]))
    # C8
    ets = full[full.series != LATE]
    cs = SG.common_series({"linear": full, "ets": ets})
    bad = ets.copy()
    bad.loc[bad.series == 3, "n_test"] += 1
    try:
        SG.common_series({"linear": full, "ets": bad})
        raised = False
    except ValueError:
        raised = True
    c["C8_common_series"] = bool(list(cs) == [s for s in CODES if s != LATE] and raised)
    # C9
    pdn = SG.panel_decision(tr)
    t9 = dict(tr)
    t9["w_best"] = float(GRID[(list(GRID).index(tr["w_best"]) + 3) % len(GRID)])
    try:
        SG.panel_decision(t9)
        raised = False
    except ValueError:
        raised = True
    c["C9_panel_decision"] = bool(pdn["w_star"] == tr["w_best"] and pdn["n_series"] == len(CODES) and raised)
    # C10
    summ = SG.rule_summary(full)
    c["C10_rule_summary_counts"] = bool((summ.n == 4).all() and (summ.n_zero_var_excluded == 1).all()
                                        and int(summ.set_index("rule").loc["ungated", "n_correction_used"]) == 4)
    # C11
    extra_d = np.arange(DV0 + NV + 20, DV0 + NV + NT)
    t11 = dict(tr)
    for k, v in (("y_test", np.full(len(extra_d), 4.2)), ("s1_test", np.full(len(extra_d), 4.0)),
                 ("correction_test", np.full(len(extra_d), 0.1)), ("series_test", np.full(len(extra_d), 99)),
                 ("days_test", extra_d)):
        t11[k] = np.concatenate([tr[k], v.astype(tr[k].dtype)])
    f11 = SG.series_decisions(t11)
    c["C11_test_only_series_excluded"] = bool(frames_equal(f11, full) and
                                              f11.attrs["excluded_series"] == {"no_validation_rows": [99], "no_test_rows": []}
                                              and SG.panel_decision(t11)["n_test"] == len(t11["y_test"]))
    RES["C_synthetic"] = c
    RES["C_synthetic"]["passed"] = all(v for k, v in c.items() if not k.endswith("detail"))


# ------------------------------------------------------------------------------- D
def runtime_rossmann():
    z = np.load(RESULTS / "stage1" / "s1a_trace_rossmann_V3.npz")
    k = "struct_linear"
    tr = {x: z[f"{k}|{x}"] for x in ("y_val", "s1_val", "corrections_val", "resid_r2", "val_rmse", "y_test",
                                     "s1_test", "correction_test", "g_best", "w_best")}
    tr.update(gate_grid=z["gate_grid"], series_val=z["val_store"].astype(np.int64), days_val=z["val_day"],
              series_test=z["test_store"].astype(np.int64), days_test=z["test_day"])
    t0 = time.time()
    df = SG.series_decisions(tr)
    num = df.select_dtypes("number")
    RES["D_runtime_rossmann_V3_struct_linear"] = {
        "note": "development data; runtime and shape only, no accuracy printed",
        "n_series": int(len(df)), "n_columns": int(df.shape[1]),
        "n_blocks_min_max": [int(df.n_blocks.min()), int(df.n_blocks.max())],
        "all_numeric_finite_except_documented_nan": bool(np.isfinite(num.drop(columns=[c for c in num.columns if c.startswith("R2")])).all().all()),
        "runtime_min": round((time.time() - t0) / 60, 2), "passed": True}


def main() -> int:
    t0 = time.time()
    check_development()
    check_synthetic()
    runtime_rossmann()
    RES["all_passed"] = all(v["passed"] for v in RES.values() if isinstance(v, dict))
    RES["runtime_min"] = round((time.time() - t0) / 60, 2)
    RES["environment"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                          "platform": sys.platform}
    out = RESULTS / "stage2" / "series_gate_check.json"
    out.write_text(json.dumps(RES, indent=2, default=str), encoding="utf-8")
    print(json.dumps(RES, indent=1, default=str))
    print(f"\nall passed: {RES['all_passed']}")
    return 0 if RES["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
