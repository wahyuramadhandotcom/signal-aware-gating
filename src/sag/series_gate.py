"""Per-series gate decisions from a panel trace (M5, Favorita).

Plan: working file, section 1J step 2. Pre-registration sections 6 (gating rules),
7 (decision units), 8 (outcomes) and 10 (sensitivity analyses). Decision D24.

Input: a panel trace, either `sag.trace.trace_arlrx` (linear, structural,
structural-linear first stage; row identifiers added with `attach_ids`) or
`sag.ets_panel.trace_arlrx_ets_panel` (ETS first stage; identifiers already included).
Stage two is trained once on the whole panel; nothing is refitted here. The correction
used for every series is the validation correction of the stage-two configuration that
the panel selected (`g_best`).

Per series i (primary decision unit, pre-registration section 7)
  * r_i = y - S1 on the validation rows of series i, c_i = selected correction on them;
  * w*_i = the gate weight minimising the validation RMSE of series i (predictions
    clipped at 0, first grid value wins ties, as in `run_arlrx`). This is the AR-LRX scalar
    gate applied at the series level (rule `scalar`); the panel's own w* is reported as
    `panel_scalar`;
  * residual signal: R2res centred (as AR-LRX) and uncentred (gain over a zero correction),
    the median centred R2res over the whole stage-two grid, and their block-bootstrap
    distributions. Blocks are calendar blocks of BLOCK days counted from the first
    validation day of the panel, so every series uses the same block boundaries; a series
    that starts late in the validation block simply has fewer blocks. Bootstrap seed =
    SEED + the integer series code given by the builder (stable across first stages);
  * MAIN RULE `sa_main` (frozen, D7-D8): w*_i if the 10th percentile of the bootstrap
    distribution of the uncentred R2res is > 0 and the validation rows of series i fall in
    at least MIN_BLOCKS blocks of BLOCK days; otherwise 0;
  * comparators and pre-registered sensitivity variants: see RULES below;
  * a series whose validation residual has zero variance (floating-point zero:
    SD <= ZERO_VAR_REL x mean |r|) is flagged; its centred R2res is undefined and set to
    NaN (centred rules then never use the correction), while the uncentred R2res stays
    defined (a constant level error can be corrected). Flagged series keep their decisions
    but are left out of H1 to H3 and counted (pre-registration section 11);
  * test outcomes on the model scale and on the original scale: RMSE of stage one alone
    (w = 0), of every rule, of the best gate weight on the test block; change against
    stage one and regret in %; decision correctness (correction used <=> w*_i beats w = 0
    on the test block).

Series without validation rows (e.g. a store that opens during the test block) cannot
receive a decision, and series without test rows have no outcome: both are left out of
the per-series table and listed in `df.attrs["excluded_series"]` (counted and reported,
pre-registration section 11). The panel-level decision keeps every row, as `run_arlrx`.

Panel level (secondary unit): `panel_decision` gives the same quantities for the whole
panel with the two-dimensional bootstrap (series x blocks) of `sag.gates`, exactly as
the development analysis did for Rossmann (`tools/s1b_dev_analysis.py`).

Only validation data enter any gate decision. Test data enter only the outcomes.
"""
from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from sag.gates import _cell_stats, _r2_from, bootstrap_r2res_panel, r2res, r2res_uncentred

SEED = 20261207
N_BOOT = 2000
BLOCK = 7            # days
PCT_MAIN = 10        # percentile of the uncentred R2res bootstrap distribution
MIN_BLOCKS = 10      # always counted in blocks of BLOCK days
ZERO_VAR_REL = 1e-12

# rule -> description (all use only validation data)
RULE_DOC = {
    "scalar": "w*_i (AR-LRX scalar gate at series level)",
    "panel_scalar": "w* of the panel (AR-LRX as published)",
    "ungated": "w = 1",
    "binary": "1 or 0, whichever has lower validation RMSE",
    "sa_point": "w*_i if centred R2res > 0",
    "sa_lb": "w*_i if 5th percentile of centred R2res > 0",
    "sa_grid": "w*_i if median centred R2res over the stage-two grid > 0",
    "sa_uncent": "w*_i if uncentred R2res > 0",
    "sa_unc_lb": "w*_i if 5th percentile of uncentred R2res > 0",
    "sa_main": "MAIN RULE: w*_i if 10th percentile of uncentred R2res > 0 and >= 10 blocks",
    "sens_p5": "main rule with the 5th percentile",
    "sens_p20": "main rule with the 20th percentile",
    "sens_b8": "main rule with at least 8 blocks",
    "sens_b12": "main rule with at least 12 blocks",
    "sens_blk14": "main rule, bootstrap blocks of 14 days (evidence still counted in 7-day blocks)",
    "sens_centred": "main rule with the centred R2res",
    "sens_boot1000": "main rule with 1,000 bootstrap replicates",
    "sens_boot5000": "main rule with 5,000 bootstrap replicates",
    "soft": "w*_i x share of bootstrap replicates with uncentred R2res > 0",
}
RULES = list(RULE_DOC)
ONOFF = [r for r in RULES if r != "soft"]
SENS_RULES = [r for r in RULES if r.startswith("sens_")]


# ---------------------------------------------------------------------------- helpers
def _rmse(y, p) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _pred(s1, c, w, clip):
    p = s1 + w * c
    return np.maximum(p, 0.0) if clip else p


def bootstrap_blocks(r, c, labels, n_boot: int, rng) -> tuple:
    """`sag.gates.bootstrap_r2res_series` with the block label of every row given
    (compact labels 0..B-1). With labels = arange(n) // block the two are identical."""
    st = _cell_stats(r, c, labels)
    B = st.shape[1]
    w = rng.multinomial(B, np.full(B, 1.0 / B), size=n_boot).astype(float)
    rep = (w @ st.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        return _r2_from(rep), _r2_from(rep, centred=False)


def _labels(t, t0, block):
    return np.unique((np.asarray(t, np.int64) - int(t0)) // block, return_inverse=True)[1]


def _pct(a, q) -> float:
    a = np.asarray(a, float)
    return float(np.percentile(a, q)) if np.all(np.isfinite(a)) else np.nan


def _share(a) -> float:
    a = np.asarray(a, float)
    return float(np.mean(a > 0)) if np.all(np.isfinite(a)) else np.nan


def _zero_var(r) -> bool:
    r = np.asarray(r, float)
    return bool(np.std(r) <= ZERO_VAR_REL * max(1.0, float(np.mean(np.abs(r)))))


def _signal_stats(boots: Mapping[str, tuple], r2c, r2u, r2grid, zero_var: bool = False) -> Dict[str, float]:
    bc, bu = boots["main"]
    if zero_var:                       # centred R2res undefined
        r2c, r2grid, bc = np.nan, np.nan, np.full_like(bc, np.nan)
    s = {"R2c": r2c, "R2u": r2u, "R2c_grid_median": r2grid,
         "R2c_p5": _pct(bc, 5), "R2c_p10": _pct(bc, 10), "R2c_share_pos": _share(bc),
         "R2u_p5": _pct(bu, 5), "R2u_p10": _pct(bu, PCT_MAIN), "R2u_p20": _pct(bu, 20),
         "R2u_share_pos": _share(bu)}
    for k in ("blk14", "boot1000", "boot5000"):
        s[f"R2u_p10_{k}"] = _pct(boots[k][1], PCT_MAIN) if k in boots else np.nan
    return s


def _rule_weights(ws: float, w_panel: float, vr, s: Mapping[str, float], n_blocks: int) -> Dict[str, float]:
    """Gate weight of every rule. `vr` = validation RMSE over the gate grid (ascending)."""
    def on(x, min_blocks=MIN_BLOCKS):
        return bool(x > 0) and n_blocks >= min_blocks     # NaN > 0 is False
    w = {"scalar": ws, "panel_scalar": float(w_panel), "ungated": 1.0,
         "binary": 1.0 if vr[-1] < vr[0] else 0.0,
         "sa_point": ws if s["R2c"] > 0 else 0.0,
         "sa_lb": ws if s["R2c_p5"] > 0 else 0.0,
         "sa_grid": ws if s["R2c_grid_median"] > 0 else 0.0,
         "sa_uncent": ws if s["R2u"] > 0 else 0.0,
         "sa_unc_lb": ws if s["R2u_p5"] > 0 else 0.0,
         "sa_main": ws if on(s["R2u_p10"]) else 0.0,
         "sens_p5": ws if on(s["R2u_p5"]) else 0.0,
         "sens_p20": ws if on(s["R2u_p20"]) else 0.0,
         "sens_b8": ws if on(s["R2u_p10"], 8) else 0.0,
         "sens_b12": ws if on(s["R2u_p10"], 12) else 0.0,
         "sens_blk14": ws if on(s["R2u_p10_blk14"]) else 0.0,
         "sens_centred": ws if on(s["R2c_p10"]) else 0.0,
         "sens_boot1000": ws if on(s["R2u_p10_boot1000"]) else 0.0,
         "sens_boot5000": ws if on(s["R2u_p10_boot5000"]) else 0.0}
    share = s["R2u_share_pos"]
    w["soft"] = ws * share if np.isfinite(share) else 0.0
    return w


def _test_outcomes(y, s1, c, grid, ws, weights, inverse, clip) -> Dict[str, object]:
    scales = [("", lambda a: a)]
    if inverse is not None:
        scales.append(("_orig", inverse))
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for sfx, f in scales:
            fy = f(y)
            R = lambda w: _rmse(fy, f(_pred(s1, c, w, clip)))      # noqa: E731
            tg = np.array([R(w) for w in grid])
            R0, Rb, Rs = tg[0], tg.min(), R(ws)
            oracle = bool(Rs < R0)
            out.update({f"test_rmse_s1{sfx}": R0, f"test_rmse_best{sfx}": Rb,
                        f"test_w_best{sfx}": float(grid[int(np.argmin(tg))]),
                        f"test_gain_pct{sfx}": (R0 - Rs) / R0 * 100, f"oracle_use{sfx}": oracle})
            for rule, w in weights.items():
                Rr = R(w)
                out[f"{rule}_rmse{sfx}"] = Rr
                out[f"{rule}_chg_vs_s1_pct{sfx}"] = (Rr - R0) / R0 * 100
                out[f"{rule}_regret_pct{sfx}"] = (Rr - Rb) / Rb * 100
                if rule != "soft":
                    out[f"{rule}_correct{sfx}"] = bool((w > 0) == oracle)
    return out


def _boots(r, c, labels_main, labels_14, n_boot, seed, sensitivity, boot_fn):
    """Bootstrap distributions; every variant draws from its own generator seeded `seed`."""
    b = {"main": boot_fn(r, c, labels_main, n_boot, np.random.default_rng(seed))}
    if sensitivity:
        b["blk14"] = boot_fn(r, c, labels_14, n_boot, np.random.default_rng(seed))
        b["boot1000"] = boot_fn(r, c, labels_main, 1000, np.random.default_rng(seed))
        b["boot5000"] = boot_fn(r, c, labels_main, 5000, np.random.default_rng(seed))
    return b


# ---------------------------------------------------------------------- one series
def decide_one(y_val, s1_val, corrections_val, g_best: int, t_val, t0: int,
               y_test, s1_test, c_test, grid, *, seed: int, w_panel: float = np.nan,
               inverse: Optional[Callable] = None, block: int = BLOCK, n_boot: int = N_BOOT,
               sensitivity: bool = True, clip: bool = True) -> Dict[str, object]:
    """Gate decision and outcomes for one series. `t_val` are integer time indices
    (days for the panels; positions for single series), `t0` the start of block 0."""
    grid = np.asarray(grid, float)
    y_val, s1_val = np.asarray(y_val, float), np.asarray(s1_val, float)
    C = np.atleast_2d(np.asarray(corrections_val, float))
    r = y_val - s1_val
    c = C[g_best]
    vr = np.array([_rmse(y_val, _pred(s1_val, c, w, clip)) for w in grid])
    j = int(np.argmin(vr))
    ws = float(grid[j])
    lab = _labels(t_val, t0, block)
    lab14 = _labels(t_val, t0, 14) if sensitivity else None
    n_blocks = int(lab.max()) + 1
    boots = _boots(r, c, lab, lab14, n_boot, seed, sensitivity, bootstrap_blocks)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2grid = float(np.median([r2res(r, C[g]) for g in range(C.shape[0])]))
    zv = _zero_var(r)
    s = _signal_stats(boots, r2res(r, c), r2res_uncentred(r, c), r2grid, zv)
    weights = _rule_weights(ws, w_panel, vr, s, n_blocks)
    row = {"n_val": len(r), "n_test": len(y_test), "n_blocks": n_blocks,
           "zero_var_residual": zv, "w_star": ws,
           "val_gain_pct": (vr[0] - vr[j]) / vr[0] * 100 if vr[0] > 0 else np.nan,
           "val_rmse_s1": float(vr[0]), **s}
    row.update({f"{k}_w": v for k, v in weights.items()})
    row.update(_test_outcomes(np.asarray(y_test, float), np.asarray(s1_test, float),
                              np.asarray(c_test, float), grid, ws, weights, inverse, clip))
    return row


# ----------------------------------------------------------------------- the panel
def _groups(series, days):
    order = np.lexsort((days, series))
    ids, start = np.unique(series[order], return_index=True)
    return ids, order, start, np.append(start[1:], len(order))


def series_decisions(trace: Mapping, *, inverse: Optional[Callable] = np.expm1,
                     naive_scale: Optional[Mapping] = None, block: int = BLOCK,
                     n_boot: int = N_BOOT, seed: int = SEED, sensitivity: bool = True,
                     clip: bool = True) -> pd.DataFrame:
    """One row per series. `trace` needs the keys of `trace_arlrx` plus series_val,
    days_val, series_test, days_test (integer series codes, integer days).
    `inverse` maps the model scale to the original scale (np.expm1 for log1p targets;
    None when the target is not transformed). `naive_scale` maps series -> in-sample
    one-step naive RMSE of the training block (original scale), for RMSSE."""
    grid = np.asarray(trace["gate_grid"], float)
    g = int(trace["g_best"])
    sv, dv = np.asarray(trace["series_val"]), np.asarray(trace["days_val"], np.int64)
    se, de = np.asarray(trace["series_test"]), np.asarray(trace["days_test"], np.int64)
    if not np.issubdtype(sv.dtype, np.integer):
        raise ValueError("series codes must be integers (builder column Store)")
    no_val = np.setdiff1d(np.unique(se), np.unique(sv))
    no_test = np.setdiff1d(np.unique(sv), np.unique(se))
    keep_v, keep_t = ~np.isin(sv, no_test), ~np.isin(se, no_val)
    t0 = int(dv.min())                     # block 0 starts on the panel's first validation day
    idx_v, idx_t = np.flatnonzero(keep_v), np.flatnonzero(keep_t)
    ids, ov, av, bv = _groups(sv[idx_v], dv[idx_v])
    ids_t, ot, at, bt = _groups(se[idx_t], de[idx_t])
    assert np.array_equal(ids, ids_t)
    ov, ot = idx_v[ov], idx_t[ot]
    yv, s1v = np.asarray(trace["y_val"], float)[ov], np.asarray(trace["s1_val"], float)[ov]
    C = np.asarray(trace["corrections_val"], float)[:, ov]
    tv = dv[ov]
    yt, s1t = np.asarray(trace["y_test"], float)[ot], np.asarray(trace["s1_test"], float)[ot]
    ct = np.asarray(trace["correction_test"], float)[ot]
    rows = []
    for k, s in enumerate(ids):
        a, b, p, q = av[k], bv[k], at[k], bt[k]
        row = decide_one(yv[a:b], s1v[a:b], C[:, a:b], g, tv[a:b], t0, yt[p:q], s1t[p:q], ct[p:q],
                         grid, seed=seed + int(s), w_panel=float(trace["w_best"]), inverse=inverse,
                         block=block, n_boot=n_boot, sensitivity=sensitivity, clip=clip)
        rows.append({"series": int(s), "seed": seed + int(s), **row})
    df = pd.DataFrame(rows)
    if naive_scale is not None:
        df.insert(4, "naive_scale", df.series.map(dict(naive_scale)).astype(float))
    df.attrs["excluded_series"] = {"no_validation_rows": [int(x) for x in no_val],
                                   "no_test_rows": [int(x) for x in no_test]}
    return df


def series_curves(trace: Mapping, *, panel: bool = False, clip: bool = True) -> Dict[int, Dict]:
    """Per series (or, with panel=True, for the whole panel as unit 0): the validation RMSE
    over the gate grid with the selected correction (model scale; its argmin is w*_i of
    `series_decisions`), the test RMSE over the grid (model scale), and the test rows
    (y, S1, correction) for outcomes. Used by `sag.multi_origin`; decisions are unchanged.
    A series without test rows gets test = None."""
    grid = np.asarray(trace["gate_grid"], float)
    g = int(trace["g_best"])
    yv, s1v = np.asarray(trace["y_val"], float), np.asarray(trace["s1_val"], float)
    cv = np.asarray(trace["corrections_val"], float)[g]
    yt, s1t = np.asarray(trace["y_test"], float), np.asarray(trace["s1_test"], float)
    ct = np.asarray(trace["correction_test"], float)

    def curve(y, s1, c):
        return np.array([_rmse(y, _pred(s1, c, w, clip)) for w in grid])
    if panel:
        return {0: {"val": curve(yv, s1v, cv), "test": curve(yt, s1t, ct), "test_rows": (yt, s1t, ct)}}
    sv, dv = np.asarray(trace["series_val"]), np.asarray(trace["days_val"], np.int64)
    se, de = np.asarray(trace["series_test"]), np.asarray(trace["days_test"], np.int64)
    ids, ov, av, bv = _groups(sv, dv)
    out = {}
    for k, s in enumerate(ids):
        o = ov[av[k]:bv[k]]
        out[int(s)] = {"val": curve(yv[o], s1v[o], cv[o]), "test": None, "test_rows": None}
    ids_t, ot, at, bt = _groups(se, de)
    for k, s in enumerate(ids_t):
        o = ot[at[k]:bt[k]]
        rows = (yt[o], s1t[o], ct[o])
        out.setdefault(int(s), {"val": None})
        out[int(s)].update(test=curve(*rows), test_rows=rows)
    return out


def panel_decision(trace: Mapping, *, inverse: Optional[Callable] = np.expm1, block: int = BLOCK,
                   n_boot: int = N_BOOT, seed: int = SEED, sensitivity: bool = True,
                   clip: bool = True) -> Dict[str, object]:
    """Secondary unit: one decision for the whole panel (as `run_arlrx`), with the
    two-dimensional bootstrap (series x blocks) of `sag.gates.bootstrap_r2res_panel`."""
    grid = np.asarray(trace["gate_grid"], float)
    g = int(trace["g_best"])
    ws = float(trace["w_best"])
    vr = np.asarray(trace["val_rmse"], float)[g]
    if not np.isclose(grid[int(np.argmin(vr))], ws):
        raise ValueError("w_best is not the validation argmin of the selected configuration")
    y, s1 = np.asarray(trace["y_val"], float), np.asarray(trace["s1_val"], float)
    r, c = y - s1, np.asarray(trace["corrections_val"], float)[g]
    sv, dv = np.asarray(trace["series_val"]), np.asarray(trace["days_val"], np.int64)

    def boot_fn(r_, c_, blk, nb, rng):
        return bootstrap_r2res_panel(r_, c_, sv, dv, blk, nb, rng)
    b = {"main": boot_fn(r, c, block, n_boot, np.random.default_rng(seed))}
    if sensitivity:
        b["blk14"] = boot_fn(r, c, 14, n_boot, np.random.default_rng(seed))
        b["boot1000"] = boot_fn(r, c, block, 1000, np.random.default_rng(seed))
        b["boot5000"] = boot_fn(r, c, block, 5000, np.random.default_rng(seed))
    n_blocks = int(np.unique((dv - dv.min()) // block).size)
    zv = _zero_var(r)
    s = _signal_stats(b, r2res(r, c), r2res_uncentred(r, c),
                      float(np.median(np.asarray(trace["resid_r2"], float))), zv)
    weights = _rule_weights(ws, ws, vr, s, n_blocks)
    j = int(np.argmin(vr))
    row = {"n_series": int(np.unique(sv).size), "n_val": len(r), "n_test": len(trace["y_test"]),
           "n_blocks": n_blocks, "zero_var_residual": zv, "w_star": ws,
           "val_gain_pct": (vr[0] - vr[j]) / vr[0] * 100, "val_rmse_s1": float(vr[0]), **s}
    row.update({f"{k}_w": v for k, v in weights.items()})
    row.update(_test_outcomes(np.asarray(trace["y_test"], float), np.asarray(trace["s1_test"], float),
                              np.asarray(trace["correction_test"], float), grid, ws, weights,
                              inverse, clip))
    return row


# -------------------------------------------------------- identifiers, scales, pooling
def to_days(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[D]").astype(np.int64)


def attach_ids(trace: Mapping, dataset, series_col: str = "Store") -> Dict:
    """Add series and day identifiers of the validation and test rows of a
    `protocol.PanelDataset` to a `trace_arlrx` result (rows are in dataset order)."""
    fr = dataset.frame
    i_tr, i_va = dataset.i_train_end, dataset.i_val_end
    ser = fr[series_col].to_numpy()
    days = to_days(fr[dataset.date_col])
    out = dict(trace)
    out.update(series_val=ser[i_tr:i_va], days_val=days[i_tr:i_va],
               series_test=ser[i_va:], days_test=days[i_va:])
    if len(out["series_val"]) != len(trace["y_val"]) or len(out["series_test"]) != len(trace["y_test"]):
        raise ValueError("trace and dataset rows do not match")
    return out


def naive_scales(y, series, days, inverse: Optional[Callable] = np.expm1) -> pd.Series:
    """In-sample one-step naive RMSE per series on the original scale (RMSSE
    denominator, pre-registration section 8): differences between consecutive days only.
    A series whose training block is constant (e.g. a product family recorded only as
    zeros before a store sold it) has a zero naive RMSE: its RMSSE is undefined, the scale
    is returned as NaN, and the series is left out of RMSSE pooling only (D24)."""
    y = np.asarray(y, float)
    y = inverse(y) if inverse is not None else y
    df = pd.DataFrame({"s": np.asarray(series), "d": np.asarray(days, np.int64), "y": y}).sort_values(["s", "d"])
    dy, dd = df.groupby("s")["y"].diff(), df.groupby("s")["d"].diff()
    e = dy.where(dd == 1)
    sc = np.sqrt((e ** 2).groupby(df["s"]).mean())
    return sc.where(sc > 0).rename("naive_scale")


def naive_scales_from_dataset(dataset, series_col: str = "Store",
                              inverse: Optional[Callable] = np.expm1) -> pd.Series:
    fr = dataset.frame.iloc[:dataset.i_train_end]
    return naive_scales(fr[dataset.target_col], fr[series_col], to_days(fr[dataset.date_col]), inverse)


def common_series(tables: Mapping[str, pd.DataFrame]) -> np.ndarray:
    """Series present for every first stage (pre-registration section 11). Asserts that a
    common series has the same validation and test rows under every first stage."""
    sets = [set(t.series) for t in tables.values()]
    common = np.array(sorted(set.intersection(*sets)), dtype=int)
    ref = None
    for name, t in tables.items():
        n = t.set_index("series").loc[common, ["n_val", "n_test"]]
        if ref is None:
            ref = n
        elif not n.equals(ref):
            raise ValueError(f"first stage {name}: rows differ on common series")
    return common


def rule_summary(df: pd.DataFrame, sfx: str = "_orig", rules=RULES) -> pd.DataFrame:
    """Per rule over the series of `df` (zero-variance residual series left out and counted)."""
    keep = df[~df.zero_var_residual]
    out = []
    for rule in rules:
        chg = keep[f"{rule}_chg_vs_s1_pct{sfx}"]
        ratio = keep[f"{rule}_rmse{sfx}"] / keep[f"test_rmse_s1{sfx}"]
        out.append({"rule": rule, "n": len(keep), "n_zero_var_excluded": int(df.zero_var_residual.sum()),
                    "n_correction_used": int((keep[f"{rule}_w"] > 0).sum()),
                    "mean_chg_vs_s1_pct": chg.mean(), "worst_chg_vs_s1_pct": chg.max(),
                    "n_worse_than_s1": int((chg > 1e-12).sum()),
                    "geo_mean_rmse_ratio": float(np.exp(np.mean(np.log(ratio)))),
                    "mean_regret_pct": keep[f"{rule}_regret_pct{sfx}"].mean(),
                    "max_regret_pct": keep[f"{rule}_regret_pct{sfx}"].max(),
                    "decision_accuracy": (keep[f"{rule}_correct{sfx}"].mean() if rule in ONOFF else np.nan)})
    return pd.DataFrame(out)
