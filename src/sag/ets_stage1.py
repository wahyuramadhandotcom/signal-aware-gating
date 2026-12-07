"""AR-LRX with an exponential smoothing (ETS) first stage, for single series (PharmaSales).

Stage one
  * ETS specification: the five candidates of exp14 (additive errors), chosen per series
    on validation RMSE of ETS alone, exactly as exp14 does (`exp14_pharma_ets.ets_one_step`).
  * Validation / test predictions: parameters estimated on the fitting block (train, or
    train + validation for the final refit), then rolling one-step filtering, as in exp14.
  * Residuals that train stage two are FORWARD-ONLY: the fitting block is cut into
    N chronological folds; the stage-one prediction for fold f uses parameters estimated on
    folds 1..f-1 only. Fold 1 is a burn-in and is not used to train stage two. If the chosen
    specification cannot be fitted on a short early window, simple exponential smoothing is
    used for that fold and the fallback is counted.
Stage two and gate: identical to `run_arlrx` (XGBoost grid, gate grid, selection on
validation RMSE only, refit on train + validation, test predicted once, clipping at 0).
Returns the same keys as `sag.trace.trace_arlrx`, plus ETS-specific fields.
"""
from __future__ import annotations

import json
from typing import Dict, Sequence

import numpy as np

from sag.paths import ARLRX, use_arlrx

use_arlrx()
import sys  # noqa: E402
sys.path.insert(0, str(ARLRX / "tools"))
import exp14_pharma_ets as E14               # noqa: E402
from src.experiments import arlrx as A       # noqa: E402
from src.experiments import protocol as P    # noqa: E402

SES = (None, False, None)


def select_spec(y, i_train_end, i_val_end, sp):
    """Exactly exp14: best specification by validation RMSE of ETS alone (first wins ties)."""
    best, best_rmse, n_failed = None, np.inf, 0
    for spec in E14.SPECS:
        try:
            vp, _ = E14.ets_one_step(y, i_train_end, i_val_end, spec, sp)
            if not np.all(np.isfinite(vp)):
                raise ValueError("non-finite")
        except Exception:
            n_failed += 1
            continue
        r = float(np.sqrt(np.mean((y[i_train_end:i_val_end] - vp) ** 2)))
        if r < best_rmse:
            best, best_rmse = spec, r
    return best, best_rmse, n_failed


def forward_residual_stage1(y, n_block, spec, sp, n_folds):
    """Forward-only stage-one predictions inside y[:n_block]; returns (start, pred, n_fallback)."""
    bounds = P._chrono_fold_bounds(n_block, n_folds)
    start = int(bounds[1])
    pred = np.empty(n_block - start)
    n_fallback = 0
    for f in range(1, n_folds):
        lo, hi = int(bounds[f]), int(bounds[f + 1])
        try:
            p, _ = E14.ets_one_step(y, lo, hi, spec, sp)
            if not np.all(np.isfinite(p)):
                raise ValueError("non-finite")
        except Exception:
            p, _ = E14.ets_one_step(y, lo, hi, SES, sp)
            n_fallback += 1
        pred[lo - start:hi - start] = p
    return start, pred, n_fallback


def trace_arlrx_ets(d, sp: int, param_grid: Dict[str, Sequence], gate_grid=A.GATE_GRID,
                    n_folds: int = A.N_CROSS_FIT_FOLDS, clip_nonnegative: bool = True) -> Dict:
    y = d.y
    i_tr, i_va = d.i_train_end, d.i_val_end
    spec, ets_val_rmse, n_failed = select_spec(y, i_tr, i_va, sp)
    grid = P.param_grid_list(param_grid)
    gate_grid = list(gate_grid)

    # phase 1: selection on validation
    s1_va, _ = E14.ets_one_step(y, i_tr, i_va, spec, sp)
    start, s1_tr, fb1 = forward_residual_stage1(y, i_tr, spec, sp, n_folds)
    X_tr, r_tr = d.X_train[start:], y[start:i_tr] - s1_tr
    X_va, y_va = d.X_val, d.y_val
    residual_va = y_va - s1_va
    corrections_va = np.empty((len(grid), len(y_va)))
    resid_r2 = np.full(len(grid), np.nan)
    val_rmse = np.empty((len(grid), len(gate_grid)))
    best = {"rmse": np.inf, "g": None, "w": 0.0, "pred": None}
    ss_tot = float(np.sum((residual_va - residual_va.mean()) ** 2))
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
            if rm < best["rmse"]:
                best = {"rmse": rm, "g": g, "w": float(w), "pred": pred}

    # phase 2: refit on train + validation, test predicted once
    s1_te, _ = E14.ets_one_step(y, i_va, len(y), spec, sp)
    start2, s1_tv, fb2 = forward_residual_stage1(y, i_va, spec, sp, n_folds)
    final = P.make_xgb(grid[best["g"]]).fit(d.X_trainval[start2:], y[start2:i_va] - s1_tv)
    corr_te = final.predict(d.X_test)
    test_pred = s1_te + best["w"] * corr_te
    if clip_nonnegative:
        test_pred = np.maximum(test_pred, 0.0)
    return {"grid": grid, "g_best": int(best["g"]), "w_best": best["w"],
            "y_val": np.asarray(y_va, float), "s1_val": np.asarray(s1_va, float),
            "residual_val": np.asarray(residual_va, float), "corrections_val": corrections_va,
            "resid_r2": resid_r2, "val_rmse": val_rmse, "val_pred": np.asarray(best["pred"], float),
            "y_test": np.asarray(d.y_test, float), "s1_test": np.asarray(s1_te, float),
            "correction_test": np.asarray(corr_te, float), "test_pred": np.asarray(test_pred, float),
            "ets_spec": json.dumps({"trend": spec[0], "damped": spec[1], "seasonal": spec[2]}),
            "ets_val_rmse": ets_val_rmse, "ets_n_failed_specs": n_failed,
            "n_fallback_folds": fb1 + fb2, "n_burn_in_train": start, "n_burn_in_trainval": start2}
