"""AR-LRX with an ETS first stage inside a panel: one ETS model per series (M5, Favorita).

Plan: working file, section 1J step 1; pre-registration sections 5 and 11.
The single-series version for PharmaSales is `sag.ets_stage1.trace_arlrx_ets`; on a panel
with one regularly spaced series and no short windows, this module gives the same numbers
(checked by `tools/s2_30_ets_panel_check.py`).

Stage one, per series i (all fits on the log1p target, one step ahead)
  * Specification: the five exp14 candidates (additive errors; SES, Holt, damped trend,
    seasonal, damped trend + seasonal; period 7), chosen per series on the validation
    RMSE of ETS alone (first candidate wins ties). A series whose training block is
    shorter than MIN_SEASONAL_FIT (56 days) is given simple exponential smoothing (SES)
    only; a series with fewer than MIN_FIT (14) training days is excluded and counted.
  * Validation / test predictions: parameters estimated on train (or train + validation),
    then rolling one-step filtering with fixed parameters, exactly as exp14.
  * Training residuals for stage two are FORWARD-ONLY. The dates of the block (train, or
    train + validation) are cut into N_FOLDS chronological folds that are COMMON to all
    series. The prediction for a series in fold f uses parameters estimated on that
    series' observations before the start of fold f only. Fold 1 is a burn-in and never
    trains stage two. Per series and fold:
      - fewer than MIN_FIT observations before the fold: no prediction, the rows are
        burn-in (late-starting series, counted);
      - fewer than MIN_SEASONAL_FIT: SES is used (counted as a short window);
      - the chosen specification fails: SES is used (counted as a fallback);
      - SES fails as well: the rows are burn-in (counted).
  * Final fit (train + validation) failing for the chosen specification: the series is
    excluded from the ETS analyses and counted (pre-registration section 11); its rows
    are left out of validation and test outputs.

Stage two and the panel-level gate: as `run_arlrx` and `sag.trace.trace_arlrx` (XGBoost
grid trained once on the whole panel, gate grid, selection on validation RMSE only, refit
on train + validation, test predicted once, clipping at 0). Per-series gate decisions are
made later from the returned validation components (`sag.series_gate`).

Nothing in the AR-LRX code is changed.
"""
from __future__ import annotations

import json
import time
import warnings
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from sag.ets_stage1 import A, E14, P, SES

MIN_FIT = 14             # days; shorter history -> no stage-one prediction
MIN_SEASONAL_FIT = 56    # days (8 weeks); shorter fitting window -> SES only
N_FOLDS = A.N_CROSS_FIT_FOLDS
STATUS_OK = "ok"


def _quiet() -> None:
    warnings.filterwarnings("ignore")


def _one_step(y, n_fit, n_end, spec, sp):
    """`exp14.ets_one_step`; failure (exception or non-finite prediction) -> (None, False)."""
    try:
        p, conv = E14.ets_one_step(y, n_fit, n_end, spec, sp)
    except Exception:
        return None, False
    if not np.all(np.isfinite(p)):
        return None, False
    return p, bool(conv)


def _spec_json(spec) -> str:
    if spec is None:
        return ""
    return json.dumps({"trend": spec[0], "damped": spec[1], "seasonal": spec[2]})


def select_spec(y, n_tr, n_va, sp):
    """Best candidate on validation RMSE of ETS alone (as exp14). Returns
    (spec, val_pred, val_converged, n_candidates, n_failed)."""
    specs = E14.SPECS if n_tr >= MIN_SEASONAL_FIT else [SES]
    best, best_rmse, best_pred, best_conv, n_failed = None, np.inf, None, False, 0
    for spec in specs:
        p, conv = _one_step(y, n_tr, n_va, spec, sp)
        if p is None:
            n_failed += 1
            continue
        r = float(np.sqrt(np.mean((y[n_tr:n_va] - p) ** 2)))
        if r < best_rmse:
            best, best_rmse, best_pred, best_conv = spec, r, p, conv
    return best, best_pred, best_conv, len(specs), n_failed


def forward_predictions(y, cuts, spec, sp):
    """Forward-only stage-one predictions for y[:cuts[-1]].

    cuts: series-local positions of the common fold boundaries, cuts[0] = 0,
    cuts[-1] = length of the block. Returns (pred with NaN on burn-in rows, counts)."""
    n = int(cuts[-1])
    pred = np.full(n, np.nan)
    c = {"short_window_folds": 0, "fallback_folds": 0, "late_start_rows": 0,
         "failed_rows": 0, "burn_in_rows": int(cuts[1] - cuts[0])}
    for f in range(1, len(cuts) - 1):
        lo, hi = int(cuts[f]), int(cuts[f + 1])
        if hi <= lo:
            continue
        if lo < MIN_FIT:
            c["late_start_rows"] += hi - lo
            continue
        use = spec
        if lo < MIN_SEASONAL_FIT and spec != SES:
            use = SES
            c["short_window_folds"] += 1
        p, _ = _one_step(y, lo, hi, use, sp)
        if p is None and use != SES:
            p, _ = _one_step(y, lo, hi, SES, sp)
            c["fallback_folds"] += 1
        if p is None:
            c["failed_rows"] += hi - lo
            continue
        pred[lo:hi] = p
    return pred, c


def _cuts(days, bounds, n_block):
    """Positions in one series of the common fold boundaries.

    `bounds` = start day of each of the N_FOLDS folds; returns N_FOLDS + 1 cut points."""
    return np.concatenate([np.searchsorted(days, bounds, side="left"), [n_block]]).astype(int)


def fit_series(y, days, day_tr, day_va, bounds_tr, bounds_tv, sp) -> Dict:
    """All ETS work for one series. `days` are integer days, strictly increasing."""
    _quiet()
    n = len(y)
    n_tr = int(np.searchsorted(days, day_tr, side="left"))
    n_va = int(np.searchsorted(days, day_va, side="left"))
    out = {"n_train": n_tr, "n_val": n_va - n_tr, "n_test": n - n_va, "status": STATUS_OK,
           "spec": None, "ses_only": n_tr < MIN_SEASONAL_FIT, "n_candidates": 0,
           "n_specs_failed": 0, "val_converged": False, "test_converged": False,
           "s1_tr": None, "s1_tv": None, "s1_val": None, "s1_test": None}
    if n_tr < MIN_FIT:
        out["status"] = "excluded_short_train"
        return out
    spec, vp, vconv, n_cand, n_fail = select_spec(y, n_tr, n_va, sp)
    out.update(n_candidates=n_cand, n_specs_failed=n_fail, val_converged=vconv)
    if spec is None:
        out["status"] = "excluded_no_specification"
        return out
    out["spec"], out["s1_val"] = spec, vp
    s1_tr, c_tr = forward_predictions(y, _cuts(days, bounds_tr, n_tr), spec, sp)
    s1_tv, c_tv = forward_predictions(y, _cuts(days, bounds_tv, n_va), spec, sp)
    out["s1_tr"], out["s1_tv"] = s1_tr, s1_tv
    for k, v in c_tr.items():
        out[f"tr_{k}"] = v
    for k, v in c_tv.items():
        out[f"tv_{k}"] = v
    te, tconv = _one_step(y, n_va, n, spec, sp)
    out["test_converged"] = tconv
    if te is None:
        out["status"] = "excluded_final_fit_failed"
        return out
    out["s1_test"] = te
    return out


def _fold_start_days(days_block_unique, n_folds):
    """Start day of each fold; the folds are those of `protocol._chrono_fold_bounds` over
    the block's distinct days, so a single regularly spaced series gets exactly the folds
    of `sag.ets_stage1.forward_residual_stage1`."""
    b = P._chrono_fold_bounds(len(days_block_unique), n_folds)
    return days_block_unique[b[:-1]]


def ets_stage1_panel(y, days, series, i_train_end, i_val_end, sp: int = 7,
                     n_folds: int = N_FOLDS, n_jobs: int = 1, check_regular: bool = True) -> Dict:
    """Stage one for every series. Rows must be sorted by day (then series), and the split
    must be by day. Returns panel-aligned arrays (NaN where there is no stage-one value)
    and a per-series table."""
    y = np.asarray(y, float)
    days = np.asarray(days, np.int64)
    series = np.asarray(series)
    if np.any(np.diff(days) < 0):
        raise ValueError("rows must be sorted by day")
    day_tr, day_va = int(days[i_train_end]), int(days[i_val_end])
    if not (days[i_train_end - 1] < day_tr and days[i_val_end - 1] < day_va):
        raise ValueError("the split must be by day")
    bounds_tr = _fold_start_days(np.unique(days[:i_train_end]), n_folds)
    bounds_tv = _fold_start_days(np.unique(days[:i_val_end]), n_folds)
    idx = pd.Series(np.arange(len(y))).groupby(series, sort=True).indices
    ids = list(idx.keys())
    if check_regular:
        for s in ids:
            if np.any(np.diff(days[idx[s]]) != 1):
                raise ValueError(f"series {s} is not regularly spaced (daily)")

    jobs = [(y[idx[s]], days[idx[s]], day_tr, day_va, bounds_tr, bounds_tv, sp) for s in ids]
    if n_jobs == 1:
        res = [fit_series(*j) for j in jobs]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=n_jobs)(delayed(fit_series)(*j) for j in jobs)

    n_rows = len(y)
    s1_tr = np.full(i_train_end, np.nan)
    s1_tv = np.full(i_val_end, np.nan)
    s1_val = np.full(i_val_end - i_train_end, np.nan)
    s1_test = np.full(n_rows - i_val_end, np.nan)
    table = []
    for s, r in zip(ids, res):
        pos = idx[s]
        n_tr, n_va = r["n_train"], r["n_train"] + r["n_val"]
        if r["s1_tr"] is not None:
            s1_tr[pos[:n_tr]] = r["s1_tr"]
            s1_tv[pos[:n_va]] = r["s1_tv"]
        if r["status"] == STATUS_OK:
            s1_val[pos[n_tr:n_va] - i_train_end] = r["s1_val"]
            s1_test[pos[n_va:] - i_val_end] = r["s1_test"]
        row = {k: v for k, v in r.items() if not k.startswith("s1_")}
        row["series"] = s
        row["spec"] = _spec_json(r["spec"])
        table.append(row)
    table = pd.DataFrame(table)
    count_cols = [c for c in table.columns if c.startswith(("tr_", "tv_"))]
    table[count_cols] = table[count_cols].fillna(0).astype(int)
    lead = ["series", "status", "spec", "ses_only", "n_train", "n_val", "n_test"]
    table = table[lead + [c for c in table.columns if c not in lead]]
    return {"s1_train_fwd": s1_tr, "s1_trainval_fwd": s1_tv, "s1_val": s1_val,
            "s1_test": s1_test, "series_table": table}


def summarise(table: pd.DataFrame, st: Dict) -> Dict:
    """Counts reported with every run (pre-registration section 11)."""
    ok = table.status == STATUS_OK
    s = {"n_series": int(len(table)), "n_ok": int(ok.sum()),
         "n_excluded_by_status": {k: int(v) for k, v in table.status.value_counts().items() if k != STATUS_OK},
         "n_ses_only_short_train": int((ok & table.ses_only).sum()),
         "spec_counts": {k: int(v) for k, v in table.loc[ok, "spec"].value_counts().items()},
         "n_val_nonconverged": int((ok & ~table.val_converged).sum()),
         "n_test_nonconverged": int((ok & ~table.test_converged).sum()),
         "s2_train_rows": int(np.isfinite(st["s1_train_fwd"]).sum()),
         "s2_trainval_rows": int(np.isfinite(st["s1_trainval_fwd"]).sum()),
         "val_rows": int(np.isfinite(st["s1_val"]).sum()),
         "test_rows": int(np.isfinite(st["s1_test"]).sum())}
    for c in table.columns:
        if c.startswith(("tr_", "tv_")):
            s[c] = int(table[c].sum())
    return s


def trace_arlrx_ets_panel(X, y, days, series, i_train_end, i_val_end,
                          param_grid: Dict[str, Sequence], sp: int = 7,
                          gate_grid=A.GATE_GRID, n_folds: int = N_FOLDS,
                          clip_nonnegative: bool = True, n_jobs: int = 1,
                          check_regular: bool = True) -> Dict:
    """AR-LRX(ETS) on a panel. Returns the keys of `sag.trace.trace_arlrx` (restricted to the
    rows of series kept for the ETS analyses) plus row identifiers and ETS bookkeeping."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    days = np.asarray(days, np.int64)
    series = np.asarray(series)
    i_tr, i_va = int(i_train_end), int(i_val_end)
    t0 = time.time()
    st = ets_stage1_panel(y, days, series, i_tr, i_va, sp, n_folds, n_jobs, check_regular)
    t_ets = time.time() - t0

    grid = P.param_grid_list(param_grid)
    gate_grid = list(gate_grid)

    # phase 1: selection on validation only
    m_tr = np.isfinite(st["s1_train_fwd"])
    X_tr = X[:i_tr][m_tr]
    r_tr = y[:i_tr][m_tr] - st["s1_train_fwd"][m_tr]
    rows_val = np.flatnonzero(np.isfinite(st["s1_val"]))
    X_va = X[i_tr:i_va][rows_val]
    y_va = y[i_tr:i_va][rows_val]
    s1_va = st["s1_val"][rows_val]
    residual_va = y_va - s1_va
    stage1_val_rmse = float(np.sqrt(np.mean((y_va - s1_va) ** 2)))
    ss_tot = float(np.sum((residual_va - residual_va.mean()) ** 2))
    corrections_va = np.empty((len(grid), len(y_va)))
    resid_r2 = np.full(len(grid), np.nan)
    val_rmse = np.empty((len(grid), len(gate_grid)))
    best = {"rmse": np.inf, "g": None, "w": 0.0, "pred": None}
    for g, params in enumerate(grid):
        c = P.make_xgb(params).fit(X_tr, r_tr).predict(X_va)
        corrections_va[g] = c
        resid_r2[g] = 1.0 - float(np.sum((residual_va - c) ** 2)) / ss_tot if ss_tot > 0 else np.nan
        for j, w in enumerate(gate_grid):
            pred = s1_va + w * c
            if clip_nonnegative:
                pred = np.maximum(pred, 0.0)
            rm = float(np.sqrt(np.mean((y_va - pred) ** 2)))
            val_rmse[g, j] = rm
            if rm < best["rmse"]:                       # same tie-break as run_arlrx
                best = {"rmse": rm, "g": g, "w": float(w), "pred": pred}

    # phase 2: refit on train + validation, test predicted once
    m_tv = np.isfinite(st["s1_trainval_fwd"])
    final = P.make_xgb(grid[best["g"]]).fit(X[:i_va][m_tv], y[:i_va][m_tv] - st["s1_trainval_fwd"][m_tv])
    rows_test = np.flatnonzero(np.isfinite(st["s1_test"]))
    corr_te = final.predict(X[i_va:][rows_test])
    s1_te = st["s1_test"][rows_test]
    test_pred = s1_te + best["w"] * corr_te
    if clip_nonnegative:
        test_pred = np.maximum(test_pred, 0.0)
    t_all = time.time() - t0

    table = st["series_table"]
    return {"grid": grid, "gate_grid": np.asarray(gate_grid, float),
            "g_best": int(best["g"]), "w_best": best["w"], "stage1_val_rmse": stage1_val_rmse,
            "y_val": y_va, "s1_val": s1_va, "residual_val": residual_va,
            "corrections_val": corrections_va, "resid_r2": resid_r2, "val_rmse": val_rmse,
            "val_pred": np.asarray(best["pred"], float),
            "y_test": y[i_va:][rows_test], "s1_test": s1_te,
            "correction_test": np.asarray(corr_te, float), "test_pred": np.asarray(test_pred, float),
            # row identifiers (rows_* index the validation / test block of the panel)
            "rows_val": rows_val, "rows_test": rows_test,
            "series_val": series[i_tr:i_va][rows_val], "series_test": series[i_va:][rows_test],
            "days_val": days[i_tr:i_va][rows_val], "days_test": days[i_va:][rows_test],
            # stage-one bookkeeping
            "s1_train_fwd": st["s1_train_fwd"], "s1_trainval_fwd": st["s1_trainval_fwd"],
            "series_table": table, "ets_summary": summarise(table, st),
            "runtime_s": {"ets": round(t_ets, 1), "total": round(t_all, 1)}}


def to_days(dates) -> np.ndarray:
    return pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[D]").astype(np.int64)


def trace_panel_dataset(d, param_grid: Dict[str, Sequence], sp: int = 7, n_jobs: int = 1,
                        **kw) -> Dict:
    """Convenience wrapper for a `protocol.PanelDataset` (M5, Favorita builders)."""
    fr = d.frame
    return trace_arlrx_ets_panel(d.X, d.y, to_days(fr[d.date_col]), fr["Store"].to_numpy(),
                                 d.i_train_end, d.i_val_end, param_grid, sp=sp, n_jobs=n_jobs, **kw)
