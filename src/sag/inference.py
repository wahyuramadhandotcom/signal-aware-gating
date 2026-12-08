"""Inference for the confirmatory study (plan section 1J step 4; pre-registration
section 9; decision D26).

Two parts.

1. Forecast-accuracy inference, reported with every comparison of two forecasts:
   * `dm_hln`: Diebold-Mariano test with the Harvey-Leybourne-Newbold correction, per
     series; this IS `protocol.diebold_mariano` of the pinned AR-LRX code;
   * `panel_compare`: for a panel, the procedures of the published AR-LRX inference
     (external/arlrx/tools/groupB_inference.py, reviewer point R1-4), copied with the
     same random draws: observation-level DM, date-aggregated DM with a Newey-West
     (Bartlett) variance, moving-block bootstrap over dates (7 and 14 days), cluster
     bootstrap over series, and the two-way (series x 7-day block) bootstrap of the
     relative RMSE difference; `bh_adjust` is its Benjamini-Hochberg adjustment.

2. Hypothesis tests H1 to H7 on the per-series decision tables (`sag.series_gate`) and
   multi-origin tables (`sag.multi_origin`), as fixed in D26:
   * each confirmation dataset is analysed on its own; H2 and H3 (primary) are
     supported only if supported in both M5 and Favorita (intersection-union, each at
     alpha = 0.05, no further adjustment);
   * decision units are series x first stage, on the series common to all four first
     stages (pre-registration section 11), primary split for H1-H3, H6, H7, rolling
     origins for H4, earthquake origins for H5;
   * the inference unit is the SERIES, because the same series under four first stages
     shares its data: rank and sign tests use the per-series mean over its qualifying
     units; intervals and correlations use a cluster bootstrap over series
     (N_BOOT replicates, percentile intervals, fixed seeds);
   * outcomes on the original scale; zero-variance residual units are left out of H1 to
     H3 (D24);
   * secondary hypotheses with a p-value (H4, H5, H5b, H6b, H7, both datasets) form one
     Benjamini-Hochberg family; H1 and H6a are decided by their pre-registered intervals.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd
from scipy import stats

from sag import multi_origin as MO
from sag import series_gate as SG
from sag.trace import P

ALPHA = 0.05
N_BOOT = 2000
SEED_INF = 20261208
H3_MEAN_TOL = 0.5      # % ; upper limit of the 90% interval of the mean loss
H3_UNIT_TOL = 2.0      # % ; per-unit loss reported above this value
H3_UNIT_SHARE = 0.10   # supported only if units above H3_UNIT_TOL are < 10%
H6A_TOL = 0.5          # % ; upper limit of the 90% interval of the mean change vs ETS
SFX = "_orig"
PRIMARY = ("H2", "H3")


# =========================================================================== part 1
def dm_hln(y, pred_a, pred_b, h: int = 1) -> Dict[str, float]:
    """Per-series DM test with HLN correction (pinned AR-LRX implementation)."""
    return P.diebold_mariano(y, pred_a, pred_b, h=h)


def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaN kept (as groupB_inference)."""
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def newey_west_dm(d, lag: int):
    """DM statistic with a Bartlett-kernel long-run variance; t(T-1) reference."""
    d = np.asarray(d, dtype=float)
    T = len(d)
    u = d - d.mean()
    lrv = u @ u / T
    for k in range(1, lag + 1):
        lrv += 2 * (1 - k / (lag + 1)) * (u[k:] @ u[:-k]) / T
    if lrv <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(lrv / T)
    return float(stat), float(2 * stats.t.sf(abs(stat), df=T - 1))


def nw_bandwidth(T: int) -> int:
    """Newey-West (1994) rule of thumb, floor(4 (T/100)^(2/9))."""
    return int(np.floor(4 * (T / 100) ** (2 / 9)))


def block_starts(rng, n_units: int, block: int, n_draw: int) -> np.ndarray:
    """Index matrix (n_draw, n_units) of a circular moving-block bootstrap."""
    n_blocks = int(np.ceil(n_units / block))
    starts = rng.integers(0, n_units, size=(n_draw, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n_units
    return idx.reshape(n_draw, -1)[:, :n_units]


def boot_summary(ratio_pct: np.ndarray, point: float) -> dict:
    lo, hi = np.percentile(ratio_pct, [2.5, 97.5])
    p = 2 * min((ratio_pct >= 0).mean(), (ratio_pct <= 0).mean())
    return {"point_pct": point, "ci_lo_pct": float(lo), "ci_hi_pct": float(hi),
            "p_boot": float(min(1.0, max(p, 1.0 / len(ratio_pct))))}


def panel_index(series, dates) -> Dict:
    d_codes, d_idx = np.unique(np.asarray(dates), return_inverse=True)
    s_codes, s_idx = np.unique(np.asarray(series), return_inverse=True)
    nD, nS = len(d_codes), len(s_codes)
    count_ds = np.zeros((nS, nD))
    np.add.at(count_ds, (s_idx, d_idx), 1)
    return {"s_idx": s_idx, "d_idx": d_idx, "nS": nS, "nD": nD, "count_ds": count_ds, "L": nw_bandwidth(nD)}


def panel_draws(idx: Mapping, B: int = N_BOOT, seed: int = P.SEED) -> Dict:
    """Random draws shared by every comparison on a panel (paired design), generated in
    the order of groupB_inference: date blocks of 7, of 14, series clusters, then the
    two-way weights."""
    nS, nD = idx["nS"], idx["nD"]
    rng = np.random.default_rng(seed)
    draws = {"date_mbb7": block_starts(rng, nD, 7, B), "date_mbb14": block_starts(rng, nD, 14, B),
             "store_cb": rng.integers(0, nS, size=(B, nS))}
    draws["w_store"] = np.stack([np.bincount(r, minlength=nS) for r in rng.integers(0, nS, size=(B, nS))])
    draws["w_date"] = np.stack([np.bincount(r, minlength=nD) for r in block_starts(rng, nD, 7, B)])
    return draws


def panel_compare(y, pred_a, pred_b, idx: Mapping, draws: Mapping) -> Dict[str, float]:
    """Forecast a vs reference b on a panel (squared-error loss, on the scale given).
    rel_diff_pct = 100 (RMSE_a / RMSE_b - 1); negative means a is more accurate."""
    y, pa, pb = (np.asarray(v, float) for v in (y, pred_a, pred_b))
    s_idx, d_idx, nS, nD = idx["s_idx"], idx["d_idx"], idx["nS"], idx["nD"]
    sse = []
    for p in (pa, pb):
        m = np.zeros((nS, nD))
        np.add.at(m, (s_idx, d_idx), (y - p) ** 2)
        sse.append(m)
    N = idx["count_ds"].sum()
    sa_d, sa_s = sse[0].sum(0), sse[0].sum(1)
    sr_d, sr_s = sse[1].sum(0), sse[1].sum(1)
    rmse_a, rmse_b = np.sqrt(sse[0].sum() / N), np.sqrt(sse[1].sum() / N)
    point = 100 * (rmse_a / rmse_b - 1)
    row = {"rmse_a": rmse_a, "rmse_b": rmse_b, "rel_diff_pct": point, "n_obs": int(N),
           "n_dates": nD, "n_series": nS}
    t = dm_hln(y, pa, pb)
    row.update({"obs_DM": t["DM"], "obs_p": t["p_value"]})
    dd = (sa_d - sr_d) / (N / nD)
    L = idx["L"]
    for lag in sorted({L, 7}):
        s, p = newey_west_dm(dd, lag)
        row[f"dateDM_NW{lag}"], row[f"dateDM_NW{lag}_p"] = s, p
    row["nw_lag_rule"] = L

    def rel(num_a, num_r):
        return 100 * (np.sqrt(num_a) / np.sqrt(num_r) - 1)
    for key in ("date_mbb7", "date_mbb14"):
        ix = draws[key]
        for kk, vv in boot_summary(rel(sa_d[ix].sum(1), sr_d[ix].sum(1)), point).items():
            if kk != "point_pct":
                row[f"{key}_{kk}"] = vv
    ix = draws["store_cb"]
    for kk, vv in boot_summary(rel(sa_s[ix].sum(1), sr_s[ix].sum(1)), point).items():
        if kk != "point_pct":
            row[f"store_cb_{kk}"] = vv
    ws, wd = draws["w_store"], draws["w_date"]
    num_a = (ws * (sse[0] @ wd.T).T).sum(1)
    num_b = (ws * (sse[1] @ wd.T).T).sum(1)
    for kk, vv in boot_summary(rel(num_a, num_b), point).items():
        if kk != "point_pct":
            row[f"twoway_{kk}"] = vv
    return row


def rule_test_predictions(trace: Mapping, decisions: pd.DataFrame, rule: str, clip: bool = True) -> np.ndarray:
    """Test predictions (model scale, trace row order) when every series uses its own
    gate weight under `rule`; rows of series without a decision are NaN."""
    w = decisions.set_index("series")[f"{rule}_w"]
    ws = pd.Series(np.asarray(trace["series_test"])).map(w).to_numpy(float)
    p = np.asarray(trace["s1_test"], float) + ws * np.asarray(trace["correction_test"], float)
    return np.maximum(p, 0.0) if clip else p


# =========================================================================== part 2
def primary_units(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-series decision tables of the four first stages of one split, restricted to
    the common series, stacked with a `first_stage` column."""
    common = SG.common_series(tables)
    out = [t[t.series.isin(common)].assign(first_stage=k) for k, t in tables.items()]
    return pd.concat(out, ignore_index=True)


def _series_mean(df: pd.DataFrame, value: str) -> pd.Series:
    return df.groupby("series")[value].mean()


def _wilcoxon(x: pd.Series, alternative: str) -> Dict:
    x = x.dropna()
    nz = int((x != 0).sum())
    out = {"n_series": int(len(x)), "n_nonzero": nz, "estimate": float(x.mean()) if len(x) else np.nan,
           "median": float(x.median()) if len(x) else np.nan, "statistic": np.nan, "p": np.nan}
    if nz >= 1:
        r = stats.wilcoxon(x.to_numpy(), alternative=alternative, zero_method="wilcox")
        out.update(statistic=float(r.statistic), p=float(r.pvalue))
    return out


def _cluster_rows(series: np.ndarray, B: int, seed: int):
    """Row-index arrays of a cluster bootstrap over series (all rows of a drawn series
    move together; a series drawn twice appears twice)."""
    codes, inv = np.unique(series, return_inverse=True)
    n = len(codes)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(series))
    for _ in range(B):
        cnt = np.bincount(rng.integers(0, n, size=n), minlength=n)
        yield np.repeat(rows, cnt[inv])


def _cluster_mean_interval(df: pd.DataFrame, value: str, B: int, seed: int, level: float) -> tuple:
    v = df[value].to_numpy(float)
    reps = np.array([v[r].mean() for r in _cluster_rows(df.series.to_numpy(), B, seed)])
    a = (1 - level) / 2 * 100
    return float(np.percentile(reps, a)), float(np.percentile(reps, 100 - a)), reps


def _row(dataset, h, test, **kw) -> Dict:
    base = {"dataset": dataset, "hypothesis": h, "test": test, "n_series": np.nan, "n_units": np.nan,
            "estimate": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "statistic": np.nan, "p": np.nan,
            "supported": np.nan, "note": ""}
    base.update(kw)
    return base


def _units_h1_h3(units: pd.DataFrame) -> pd.DataFrame:
    return units[~units.zero_var_residual].copy()


def h1(units, dataset, B=N_BOOT, seed=SEED_INF + 1) -> Dict:
    """Spearman rho between validation gain and test gain, units with w* > 0, by main-rule
    decision; cluster bootstrap over series. Supported if the 5th percentile of rho_on is
    > 0 and the 95% interval of rho_on - rho_off lies above 0."""
    u = _units_h1_h3(units)
    u = u[u.w_star > 0]
    on = (u.sa_main_w > 0).to_numpy()
    vg, tg = u.val_gain_pct.to_numpy(float), u[f"test_gain_pct{SFX}"].to_numpy(float)

    def rho(r):
        o = on[r]
        out = []
        for m in (o, ~o):
            a, b = vg[r][m], tg[r][m]
            out.append(stats.spearmanr(a, b)[0] if len(a) >= 3 and np.ptp(a) > 0 and np.ptp(b) > 0 else np.nan)
        return out
    r_on, r_off = rho(np.arange(len(u)))
    reps = np.array([rho(r) for r in _cluster_rows(u.series.to_numpy(), B, seed)])
    ok = np.isfinite(reps).all(1)
    note = f"units on/off: {int(on.sum())}/{int((~on).sum())}; replicates with both groups evaluable: {int(ok.sum())}/{B}"
    if ok.sum() < 0.9 * B or not (np.isfinite(r_on) and np.isfinite(r_off)):
        return _row(dataset, "H1", "Spearman, cluster bootstrap", n_series=u.series.nunique(), n_units=len(u),
                    estimate=r_on - r_off, supported=False, note="not evaluable; " + note)
    on_p5 = float(np.percentile(reps[ok, 0], 5))
    d_lo, d_hi = np.percentile(reps[ok, 0] - reps[ok, 1], [2.5, 97.5])
    return _row(dataset, "H1", "Spearman rho_on - rho_off, cluster bootstrap 95%", n_series=u.series.nunique(),
                n_units=len(u), estimate=float(r_on - r_off), ci_lo=float(d_lo), ci_hi=float(d_hi),
                statistic=float(r_on), supported=bool(on_p5 > 0 and d_lo > 0),
                note=f"rho_on {r_on:.4f} (5th pct {on_p5:.4f}), rho_off {r_off:.4f}; " + note)


def _diff_main_scalar(u: pd.DataFrame) -> pd.Series:
    """(RMSE_main - RMSE_scalar) / RMSE_S1 x 100 = difference of the changes against S1."""
    return u[f"sa_main_chg_vs_s1_pct{SFX}"] - u[f"scalar_chg_vs_s1_pct{SFX}"]


def h2(units, dataset) -> Dict:
    """Units where the main rule does not use the correction: per-series mean of
    (RMSE_main - RMSE_scalar)/RMSE_S1; paired Wilcoxon, one-sided (< 0)."""
    u = _units_h1_h3(units)
    u = u[u.sa_main_w == 0].assign(d=lambda x: _diff_main_scalar(x))
    w = _wilcoxon(_series_mean(u, "d"), "less")
    worse = {r: int((u[f"{r}_chg_vs_s1_pct{SFX}"] > 1e-12).sum()) for r in ("sa_main", "scalar")}
    return _row(dataset, "H2", "Wilcoxon signed-rank on series means, one-sided", n_series=w["n_series"],
                n_units=len(u), estimate=w["estimate"], statistic=w["statistic"], p=w["p"],
                supported=bool(w["p"] < ALPHA) if np.isfinite(w["p"]) else False,
                note=f"nonzero series {w['n_nonzero']}; median {w['median']:.4f}; units worse than S1: "
                     f"main {worse['sa_main']}, scalar {worse['scalar']}")


def h3(units, dataset, B=N_BOOT, seed=SEED_INF + 3) -> Dict:
    """Units where the scalar correction improves on S1 on the test block (oracle_use):
    loss of the main rule against the scalar gate (>= 0 by construction). Supported if the
    upper limit of the 90% cluster-bootstrap interval of the mean loss is < 0.5% and fewer
    than 10% of these units lose more than 2%."""
    u = _units_h1_h3(units)
    u = u[u[f"oracle_use{SFX}"]].assign(d=lambda x: _diff_main_scalar(x))
    if len(u) == 0:
        return _row(dataset, "H3", "cluster bootstrap 90%", n_series=0, n_units=0, supported=np.nan,
                    note="no unit where the scalar correction helps")
    lo, hi, _ = _cluster_mean_interval(u, "d", B, seed, 0.90)
    share = float((u.d > H3_UNIT_TOL).mean())
    return _row(dataset, "H3", "mean loss, cluster bootstrap 90%", n_series=u.series.nunique(), n_units=len(u),
                estimate=float(u.d.mean()), ci_lo=lo, ci_hi=hi, statistic=share,
                supported=bool(hi < H3_MEAN_TOL and share < H3_UNIT_SHARE),
                note=f"share of units with loss > {H3_UNIT_TOL}%: {share:.4f}; min loss {u.d.min():.3g}")


def multi_origin_units(mo_tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([t.assign(first_stage=k) for k, t in mo_tables.items()], ignore_index=True)


def h4(mo_units, dataset) -> Dict:
    """Per (series, first stage) present at all four rolling origins: SD of w across
    origins, single-block minus multi-origin (mean); per-series mean; Wilcoxon one-sided (> 0)."""
    parts = []
    for fs, g in mo_units.groupby("first_stage"):
        st = MO.stability(g, gates=["single", "mo_val_mean"]).pivot(index="series", columns="gate", values="sd_w")
        parts.append((st["single"] - st["mo_val_mean"]).rename("d").reset_index().assign(first_stage=fs))
    u = pd.concat(parts, ignore_index=True)
    w = _wilcoxon(_series_mean(u, "d"), "greater")
    return _row(dataset, "H4", "Wilcoxon signed-rank on series means, one-sided", n_series=w["n_series"],
                n_units=len(u), estimate=w["estimate"], statistic=w["statistic"], p=w["p"],
                note=f"nonzero series {w['n_nonzero']}; median {w['median']:.4f}")


def h5(eq_units, dataset) -> list:
    """Earthquake origin (origin 0 of the earthquake family): regret single - regret
    multi-origin (H5) and main - main_mo (H5b); per-series mean; Wilcoxon one-sided (> 0)."""
    u = eq_units[eq_units.origin == 0]
    out = []
    for name, a, b in (("H5", "single", "mo_val_mean"), ("H5b", "main", "main_mo")):
        v = u.assign(d=u[f"{a}_regret_pct{SFX}"] - u[f"{b}_regret_pct{SFX}"])
        w = _wilcoxon(_series_mean(v, "d"), "greater")
        out.append(_row(dataset, name, f"Wilcoxon on series means of regret({a}) - regret({b}), one-sided",
                        n_series=w["n_series"], n_units=len(v), estimate=w["estimate"], statistic=w["statistic"],
                        p=w["p"], note=f"nonzero series {w['n_nonzero']}; median {w['median']:.4f}"))
    return out


def h6a(ets_units, dataset, B=N_BOOT, seed=SEED_INF + 6) -> Dict:
    """ETS first stage: change of the main rule against ETS alone. Supported if the upper
    limit of the 90% cluster-bootstrap interval of the mean change is <= 0.5%."""
    u = ets_units.assign(d=ets_units[f"sa_main_chg_vs_s1_pct{SFX}"])
    lo, hi, _ = _cluster_mean_interval(u, "d", B, seed, 0.90)
    worse = int((u.d > 1e-12).sum())
    return _row(dataset, "H6a", "mean change vs ETS, cluster bootstrap 90%", n_series=u.series.nunique(),
                n_units=len(u), estimate=float(u.d.mean()), ci_lo=lo, ci_hi=hi, supported=bool(hi <= H6A_TOL),
                note=f"units worse than ETS alone: {worse}; correction used: {int((u.sa_main_w > 0).sum())}")


def h6b(ets_units, dataset) -> Dict:
    """ETS first stage, units where the main rule uses the correction: sign test of
    improvement over ETS alone (ties dropped), one-sided."""
    u = ets_units[ets_units.sa_main_w > 0]
    d = u[f"sa_main_chg_vs_s1_pct{SFX}"]
    k, n = int((d < 0).sum()), int((d != 0).sum())
    p = float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue) if n > 0 else np.nan
    return _row(dataset, "H6b", "sign test, one-sided", n_series=u.series.nunique(), n_units=len(u),
                estimate=k / n if n else np.nan, statistic=k, p=p,
                note=f"improved {k} of {n} non-tied units")


def h7(units, dataset) -> Dict:
    """On/off decisions correct (main vs scalar): per-series mean of the difference in
    correctness over first stages; Wilcoxon one-sided (> 0). Exact McNemar per first stage
    is reported in the note (descriptive)."""
    u = units[~units.zero_var_residual]
    u = u.assign(d=u[f"sa_main_correct{SFX}"].astype(float) - u[f"scalar_correct{SFX}"].astype(float))
    w = _wilcoxon(_series_mean(u, "d"), "greater")
    mc = []
    for fs, g in u.groupby("first_stage"):
        b = int(((g.d > 0)).sum())
        c = int(((g.d < 0)).sum())
        pm = float(stats.binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else np.nan
        mc.append(f"{fs}: {b}/{c}, p={pm:.3g}")
    acc = {r: float(u[f"{r}_correct{SFX}"].mean()) for r in ("sa_main", "scalar")}
    return _row(dataset, "H7", "Wilcoxon on series means of correctness difference, one-sided",
                n_series=w["n_series"], n_units=len(u), estimate=w["estimate"], statistic=w["statistic"],
                p=w["p"], note=f"accuracy main {acc['sa_main']:.4f}, scalar {acc['scalar']:.4f}; "
                               f"McNemar (main right/scalar right) {'; '.join(mc)}")


def run_dataset(dataset: str, primary: pd.DataFrame, mo: Optional[pd.DataFrame] = None,
                eq: Optional[pd.DataFrame] = None, B: int = N_BOOT) -> pd.DataFrame:
    rows = [h1(primary, dataset, B), h2(primary, dataset), h3(primary, dataset, B)]
    if mo is not None:
        rows.append(h4(mo, dataset))
    if eq is not None:
        rows += h5(eq, dataset)
    ets = primary[primary.first_stage == "ets"]
    if len(ets):
        rows += [h6a(ets, dataset, B), h6b(ets, dataset)]
    rows.append(h7(primary, dataset))
    return pd.DataFrame(rows)


def finalise(results: pd.DataFrame) -> pd.DataFrame:
    """BH over the secondary p-value tests of all datasets; primary decisions combined
    over datasets (intersection-union)."""
    r = results.copy()
    fam = r.hypothesis.isin(["H4", "H5", "H5b", "H6b", "H7"]) & r.p.notna()
    r["q_bh"] = np.nan
    r.loc[fam, "q_bh"] = bh_adjust(r.loc[fam, "p"].to_numpy())
    r.loc[fam, "supported"] = r.loc[fam, "q_bh"] < ALPHA
    r["family"] = np.where(r.hypothesis.isin(PRIMARY), "primary", "secondary")
    comb = []
    for h in PRIMARY:
        s = r[r.hypothesis == h]
        comb.append(_row("all", h, "supported in every dataset (intersection-union)",
                         supported=bool(len(s) > 0 and s.supported.fillna(False).astype(bool).all()),
                         note=", ".join(f"{d}: {v}" for d, v in zip(s.dataset, s.supported))))
    comb = pd.DataFrame(comb).assign(family="primary", q_bh=np.nan)
    return pd.concat([r, comb], ignore_index=True)
