"""Checks of the inference code (`src/sag/inference.py`; plan section 1J step 4, D26).

A. Published identity: on Rossmann V3 (development data, the cross-fitted predictions
   of exp05b/05d/06b), `panel_compare` with `panel_draws` reproduces every column of
   every row of the published `groupB_rossmann_dependence.csv` (both scales).
B. `bh_adjust` reproduces the q-values of `groupB_pharma_tests_bh.csv` (all tests,
   within reference, distinct configurations); `bh_adjust`, `newey_west_dm`,
   `nw_bandwidth` and `block_starts` equal the published functions on random inputs.
C. `dm_hln` equals the HLN-corrected DM statistic computed by hand.
D. Dependence: duplicating every series' units four times (as four first stages would)
   leaves the series-level Wilcoxon test unchanged and the cluster-bootstrap interval
   about as wide, while an independent-unit bootstrap would shrink it by about half.
E. Calibration: under a symmetric null, the one-sided series-level Wilcoxon test
   rejects in about 5% of 1,000 simulated data sets.
F. Each hypothesis function on synthetic unit tables with a known answer (rule works /
   rule fails), statistics recomputed by hand, BH family and intersection-union.
G. `rule_test_predictions` gives, per series, the test RMSE that `series_decisions`
   reports for that rule (synthetic panel of the step-2 check).

    python tools/s2_60_inference_check.py

Output: results/stage2/inference_check.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sag import inference as I                                      # noqa: E402
from sag import series_gate as SG                                   # noqa: E402
from sag.paths import ARLRX, DEV_RESULTS, RAW, RESULTS             # noqa: E402
from sag.trace import P                                             # noqa: E402
import s2_40_series_gate_check as C40                               # noqa: E402

warnings.filterwarnings("ignore")
RES = {}


def close(a, b, tol=1e-9):
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    a, b = float(a), float(b)
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= tol * max(1.0, abs(b))


def groupb():
    sys.path.insert(0, str(ARLRX / "tools"))
    import groupB_inference as GB
    return GB


# ------------------------------------------------------------------------------ A
def check_rossmann():
    GB = groupb()
    frame = P.build_rossmann_frame(str(RAW / "rossmann" / "train.csv"), str(RAW / "rossmann" / "store.csv"))
    d = P.build_rossmann_dataset(frame, GB.VARIANT, target="log1p")
    test = d.frame.iloc[d.i_val_end:]
    dates = pd.to_datetime(test["Date"]).to_numpy()
    stores = test["Store"].to_numpy()
    y_log = d.y_test
    del frame, d
    zb = np.load(DEV_RESULTS / "exp05b_rossmann_arlrx_audit_predictions.npz")
    zd = np.load(DEV_RESULTS / "exp05d_rossmann_arlrx_dev_predictions.npz")
    z6 = np.load(DEV_RESULTS / "exp06b_rossmann_baselines_strong_predictions.npz")
    V, A = GB.VARIANT, GB.PROPOSED
    preds = {A: zd[f"{V}|{A}|test_pred"]}
    refs = [k.split("|")[0] for k in z6.files if k.endswith("|test_pred")]
    for k in refs:
        preds[k] = z6[f"{k}|test_pred"]
    for k in ["XGBoost", "AR-LRX [struct_linear]", "LR-XGB (residual, tanpa gerbang)", "S1 [structural]",
              "SeasonalNaive(store x dow x promo median)"]:
        preds[k] = zb[f"{V}|{k}|test_pred"]
        refs.append(k)
    preds["AR-LRX-Aug [struct_linear]"] = zd[f"{V}|AR-LRX-Aug [struct_linear]|test_pred"]
    refs.append("AR-LRX-Aug [struct_linear]")
    preds = {k: np.asarray(v, float) for k, v in preds.items()}
    idx = I.panel_index(stores, dates)
    draws = I.panel_draws(idx, B=2000, seed=GB.SEED)
    ref = pd.read_csv(DEV_RESULTS / "groupB_rossmann_dependence.csv").set_index(["scale", "reference"])
    names = {"rmse_a": "rmse_proposed", "rmse_b": "rmse_reference", "n_series": "n_stores"}
    bad, n = [], 0
    for scale in ("orig", "log"):
        y = np.expm1(y_log) if scale == "orig" else y_log
        tr = np.expm1 if scale == "orig" else (lambda p: p)
        for r in refs:
            row = I.panel_compare(y, tr(preds[A]), tr(preds[r]), idx, draws)
            rr = ref.loc[(scale, r)]
            n += 1
            for k, v in row.items():
                if not close(v, rr[names.get(k, k)]):
                    bad.append((scale, r, k, v, rr[names.get(k, k)]))
    RES["A_rossmann_groupB_identity"] = {"n_rows": n, "n_rows_published": len(ref), "n_mismatches": len(bad),
                                         "first": [list(map(str, b)) for b in bad[:5]],
                                         "passed": n == len(ref) and not bad}


# ------------------------------------------------------------------------------ B
def check_helpers():
    GB = groupb()
    t = pd.read_csv(DEV_RESULTS / "groupB_pharma_tests_bh.csv")
    p = t.p.where(t.valid)
    ok = close_arr(I.bh_adjust(p.to_numpy()), t.q_BH_all.to_numpy())
    within = np.full(len(t), np.nan)
    for _, g in t.groupby("reference"):
        within[g.index] = I.bh_adjust(p[g.index].to_numpy())
    ok &= close_arr(within, t.q_BH_within_ref.to_numpy())
    dist = np.full(len(t), np.nan)
    m = ~t.duplicate_of_A_lag1
    dist[m.to_numpy()] = I.bh_adjust(p[m].to_numpy())
    ok &= close_arr(dist, t.q_BH_distinct.to_numpy())
    rng = np.random.default_rng(5)
    same = True
    for _ in range(20):
        x = rng.normal(size=int(rng.integers(20, 200))) + 0.2
        lag = int(rng.integers(1, 8))
        same &= np.allclose(I.newey_west_dm(x, lag), GB.newey_west_dm(x, lag), equal_nan=True, rtol=0, atol=0)
        pv = rng.uniform(size=30)
        pv[rng.integers(0, 30, 3)] = np.nan
        same &= np.array_equal(I.bh_adjust(pv), GB.bh_adjust(pv), equal_nan=True)
        T = int(rng.integers(10, 900))
        same &= I.nw_bandwidth(T) == GB.nw_bandwidth(T)
        s = int(rng.integers(0, 10 ** 6))
        same &= np.array_equal(I.block_starts(np.random.default_rng(s), 141, 7, 50),
                               GB.block_starts(np.random.default_rng(s), 141, 7, 50))
    RES["B_helpers"] = {"pharma_bh_qvalues_identical": bool(ok), "functions_equal_published": bool(same),
                        "passed": bool(ok and same)}


def close_arr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-12)))


# ------------------------------------------------------------------------------ C
def check_dm():
    rng = np.random.default_rng(11)
    ok = True
    for _ in range(10):
        n = int(rng.integers(20, 300))
        y = rng.normal(size=n)
        a, b = y + rng.normal(scale=1.0, size=n), y + rng.normal(scale=1.1, size=n)
        d = (y - a) ** 2 - (y - b) ** 2
        dm = d.mean() / np.sqrt(np.sum((d - d.mean()) ** 2) / n / n)
        dm *= np.sqrt((n + 1 - 2 + 0) / n)
        p = 2 * stats.t.sf(abs(dm), n - 1)
        r = I.dm_hln(y, a, b)
        ok &= close(r["DM"], dm, 1e-10) and close(r["p_value"], p, 1e-10)
    RES["C_dm_hln_by_hand"] = {"passed": bool(ok)}


# ------------------------------------------------------------------------------ D, E
def check_dependence_and_calibration():
    rng = np.random.default_rng(21)
    base = pd.DataFrame({"series": np.arange(300), "d": rng.normal(0.1, 1.0, 300)})
    dup = pd.concat([base.assign(first_stage=k) for k in range(4)], ignore_index=True)
    w1 = I._wilcoxon(I._series_mean(base, "d"), "greater")
    w4 = I._wilcoxon(I._series_mean(dup, "d"), "greater")
    lo1, hi1, _ = I._cluster_mean_interval(base, "d", 2000, 3, 0.90)
    lo4, hi4, _ = I._cluster_mean_interval(dup, "d", 2000, 3, 0.90)
    v = dup.d.to_numpy()
    r = np.random.default_rng(3)
    naive = np.array([v[r.integers(0, len(v), len(v))].mean() for _ in range(2000)])
    nlo, nhi = np.percentile(naive, [5, 95])
    ratio_cluster, ratio_naive = (hi4 - lo4) / (hi1 - lo1), (nhi - nlo) / (hi1 - lo1)
    d_ok = (w1["p"] == w4["p"] and 0.9 < ratio_cluster < 1.1 and ratio_naive < 0.6)
    RES["D_dependence"] = {"wilcoxon_p_same_under_duplication": bool(w1["p"] == w4["p"]),
                           "cluster_width_ratio": round(ratio_cluster, 4), "naive_width_ratio": round(ratio_naive, 4),
                           "passed": bool(d_ok)}
    rej = 0
    rng = np.random.default_rng(31)
    for _ in range(1000):
        x = pd.DataFrame({"series": np.repeat(np.arange(150), 4), "d": rng.standard_t(4, 600)})
        rej += I._wilcoxon(I._series_mean(x, "d"), "less")["p"] < 0.05
    rate = rej / 1000
    RES["E_calibration"] = {"rejection_rate_null": rate, "passed": bool(0.035 <= rate <= 0.065)}


# ------------------------------------------------------------------------------ F
FS = ["linear", "structural", "struct_linear", "ets"]


def synth_units(rng, works: bool, n=120):
    """Half the series carry no signal (the scalar correction hurts on test, validation
    and test gains unrelated), half carry signal (the correction helps, test gain follows
    validation gain). test_gain = -scalar change, as in `series_decisions`."""
    rows = []
    for s in range(n):
        noise_series = s % 2 == 0
        for fs in FS:
            ws = float(rng.choice([0.3, 0.6, 1.0]))
            if noise_series:
                vg = rng.uniform(0.1, 3.0)
                tg = -rng.uniform(0.2, 3.0)
                main_on = (not works) and rng.uniform() < 0.8
            else:
                vg = rng.uniform(0.5, 6.0)
                tg = 0.9 * vg + rng.normal(0, 0.3)
                main_on = works or rng.uniform() < 0.2
            scal = -tg
            oracle = tg > 0
            main = scal if main_on else 0.0
            rows.append({"series": s, "first_stage": fs, "zero_var_residual": False, "w_star": ws,
                         "sa_main_w": ws if main_on else 0.0, "val_gain_pct": vg, "test_gain_pct_orig": tg,
                         "scalar_chg_vs_s1_pct_orig": scal, "sa_main_chg_vs_s1_pct_orig": main,
                         "oracle_use_orig": bool(oracle), "scalar_correct_orig": bool((ws > 0) == oracle),
                         "sa_main_correct_orig": bool(main_on == oracle)})
    return pd.DataFrame(rows)


def check_hypotheses():
    c = {}
    rng = np.random.default_rng(41)
    good, bad = synth_units(rng, True), synth_units(rng, False)
    rg = I.run_dataset("synthetic_works", good, B=500).set_index("hypothesis")
    rb = I.run_dataset("synthetic_fails", bad, B=500).set_index("hypothesis")
    c["F1_rule_works_H1_H2_H3_H6a_H7"] = bool(rg.loc["H1", "supported"] and rg.loc["H2", "supported"]
                                             and rg.loc["H3", "supported"] and rg.loc["H6a", "supported"]
                                             and rg.loc["H7", "p"] < 0.05)
    c["F2_rule_fails_H2_H3_not_supported"] = bool((not rb.loc["H2", "supported"]) and (not rb.loc["H3", "supported"]))
    # hand computations on the 'fails' table
    u = bad[bad.sa_main_w == 0]
    sm = (u.sa_main_chg_vs_s1_pct_orig - u.scalar_chg_vs_s1_pct_orig).groupby(u.series).mean()
    ref = stats.wilcoxon(sm[sm != 0], alternative="less")
    c["F3_H2_by_hand"] = close(rb.loc["H2", "p"], ref.pvalue) and close(rb.loc["H2", "statistic"], ref.statistic)
    o = bad[bad.oracle_use_orig]
    dd = o.sa_main_chg_vs_s1_pct_orig - o.scalar_chg_vs_s1_pct_orig
    c["F4_H3_estimate_share_by_hand"] = close(rb.loc["H3", "estimate"], dd.mean()) and close(rb.loc["H3", "statistic"], (dd > 2).mean()) \
        and bool((dd >= 0).all())
    e = bad[(bad.first_stage == "ets") & (bad.sa_main_w > 0)]
    k, n = int((e.sa_main_chg_vs_s1_pct_orig < 0).sum()), int((e.sa_main_chg_vs_s1_pct_orig != 0).sum())
    c["F5_H6b_by_hand"] = close(rb.loc["H6b", "p"], stats.binomtest(k, n, 0.5, alternative="greater").pvalue)
    g = good[~good.zero_var_residual]
    d7 = (g.sa_main_correct_orig.astype(float) - g.scalar_correct_orig.astype(float)).groupby(g.series).mean()
    c["F6_H7_by_hand"] = close(rg.loc["H7", "p"], stats.wilcoxon(d7[d7 != 0], alternative="greater").pvalue)
    # H4, H5 with tables from the real multi-origin code (synthetic traces of the step-3 check)
    import s2_50_multi_origin_check as C50
    traces = C50.synth_origins()
    mo, _ = C50.run(traces)
    mo_u = I.multi_origin_units({"linear": mo, "ets": mo.copy()})
    r4 = I.h4(mo_u, "synthetic")
    r5 = I.h5(mo_u, "synthetic")
    c["F7_H4_H5_run_on_real_multi_origin_tables"] = bool(r4["n_series"] > 0 and len(r5) == 2 and r5[0]["n_units"] > 0)
    st = I.MO.stability(mo, gates=["single", "mo_val_mean"]).pivot(index="series", columns="gate", values="sd_w")
    c["F8_H4_estimate_by_hand"] = close(r4["estimate"], (st["single"] - st["mo_val_mean"]).mean())
    # finalise: family and intersection-union
    fin = I.finalise(pd.concat([rg.reset_index().assign(dataset="M5"), rb.reset_index().assign(dataset="Favorita")]))
    comb = fin[(fin.dataset == "all")].set_index("hypothesis")
    sec = fin[fin.family == "secondary"]
    c["F9_intersection_union"] = bool((not comb.loc["H2", "supported"]) and (not comb.loc["H3", "supported"]))
    pv = sec[sec.hypothesis.isin(["H4", "H5", "H5b", "H6b", "H7"]) & sec.p.notna()]
    c["F10_bh_family"] = bool(np.allclose(pv.q_bh.to_numpy(), I.bh_adjust(pv.p.to_numpy())))
    c["passed"] = all(bool(v) for v in c.values())
    RES["F_hypotheses"] = {k: bool(v) for k, v in c.items()}


# ------------------------------------------------------------------------------ G
def check_rule_predictions():
    tr = C40.synthetic()
    df = SG.series_decisions(tr, sensitivity=False)
    ok = True
    for rule in ("scalar", "sa_main", "ungated", "soft"):
        p = I.rule_test_predictions(tr, df, rule)
        st = pd.Series(np.asarray(tr["series_test"]))
        for s, g in st.groupby(st):
            ix = g.index.to_numpy()
            o = np.lexsort((tr["days_test"][ix],))
            ix = ix[o]
            rm = float(np.sqrt(np.mean((np.expm1(tr["y_test"][ix]) - np.expm1(p[ix])) ** 2)))
            ok &= close(rm, df.set_index("series").loc[s, f"{rule}_rmse_orig"], 1e-10)
    RES["G_rule_predictions_match_series_rmse"] = {"passed": bool(ok)}


def main() -> int:
    t0 = time.time()
    for f in (check_helpers, check_dm, check_dependence_and_calibration, check_hypotheses,
              check_rule_predictions, check_rossmann):
        t1 = time.time()
        f()
        print(f"{f.__name__}: {round(time.time() - t1, 1)} s", flush=True)
    RES["all_passed"] = all(v["passed"] for v in RES.values() if isinstance(v, dict))
    RES["runtime_min"] = round((time.time() - t0) / 60, 2)
    RES["environment"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                          "platform": sys.platform}
    (RESULTS / "stage2" / "inference_check.json").write_text(json.dumps(RES, indent=2, default=str), encoding="utf-8")
    print(json.dumps(RES, indent=1, default=str))
    print(f"\nall passed: {RES['all_passed']}")
    return 0 if RES["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
