"""Validation trace of the AR-LRX scalar gate.

`trace_arlrx` repeats `src.experiments.arlrx.run_arlrx` (AR-LRX, tag v1.0-dissertation)
step by step, with the same functions, in the same order, and additionally returns the
validation components that `run_arlrx` computes but does not keep:

    y_val, stage-one validation prediction, residual_val,
    the stage-two validation correction for EVERY grid configuration,
    the residual R2 of every grid configuration,
    the index of the selected configuration and the selected gate weight w,
    stage-one test prediction and the final test correction.

Nothing in the AR-LRX code is changed. Every script that uses this function also
calls `run_arlrx` itself on the same dataset and asserts that both give identical
predictions, so the trace cannot drift from the published procedure unnoticed.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from sag.paths import use_arlrx

use_arlrx()
from src.experiments import arlrx as A      # noqa: E402
from src.experiments import protocol as P   # noqa: E402


def trace_arlrx(dataset,
                stage1_kind: str,
                param_grid: Dict[str, Sequence],
                gate_grid: Sequence[float] = A.GATE_GRID,
                clip_nonnegative: bool = True,
                cross_fit_folds: Optional[int] = A.N_CROSS_FIT_FOLDS) -> Dict[str, object]:
    grid = P.param_grid_list(param_grid) if param_grid else [{}]
    gate_grid = list(gate_grid)
    stage1 = A.make_stage1(stage1_kind, dataset.feature_names)

    X_tr, y_tr = dataset.X_train, dataset.y_train
    X_va, y_va = dataset.X_val, dataset.y_val

    # phase 1: selection on validation only (identical to run_arlrx)
    s1_tr_insample, s1_va = stage1(X_tr, y_tr, X_va)
    if cross_fit_folds is None:
        s1_tr = s1_tr_insample
    else:
        s1_tr = A._cross_fitted_stage1(stage1, X_tr, y_tr, cross_fit_folds)
    residual_tr = y_tr - s1_tr
    residual_va = y_va - s1_va

    s1_va_clipped = np.maximum(s1_va, 0.0) if clip_nonnegative else s1_va
    stage1_val_rmse = float(np.sqrt(np.mean((y_va - s1_va_clipped) ** 2)))

    corrections_va = np.empty((len(grid), len(y_va)), dtype=float)
    resid_r2 = np.full(len(grid), np.nan)
    val_rmse = np.empty((len(grid), len(gate_grid)), dtype=float)
    best = {"rmse": np.inf, "g": None, "w": 0.0, "pred": None}
    for g, params in enumerate(grid):
        model = P.make_xgb(params).fit(X_tr, residual_tr)
        correction_va = model.predict(X_va)
        corrections_va[g] = correction_va
        ss_tot = float(np.sum((residual_va - residual_va.mean()) ** 2))
        resid_r2[g] = (1.0 - float(np.sum((residual_va - correction_va) ** 2)) / ss_tot
                       if ss_tot > 0 else np.nan)
        for j, w in enumerate(gate_grid):
            pred = s1_va + w * correction_va
            if clip_nonnegative:
                pred = np.maximum(pred, 0.0)
            rmse = float(np.sqrt(np.mean((y_va - pred) ** 2)))
            val_rmse[g, j] = rmse
            if rmse < best["rmse"]:                 # same tie-break as run_arlrx
                best = {"rmse": rmse, "g": g, "w": float(w), "pred": pred}

    # phase 2: refit on train+validation, test predicted once (identical to run_arlrx)
    X_tv, y_tv = dataset.X_trainval, dataset.y_trainval
    s1_tv_insample, s1_te = stage1(X_tv, y_tv, dataset.X_test)
    if cross_fit_folds is None:
        s1_tv = s1_tv_insample
    else:
        s1_tv = A._cross_fitted_stage1(stage1, X_tv, y_tv, cross_fit_folds)
    final = P.make_xgb(grid[best["g"]]).fit(X_tv, y_tv - s1_tv)
    correction_te = final.predict(dataset.X_test)
    test_pred = s1_te + best["w"] * correction_te
    if clip_nonnegative:
        test_pred = np.maximum(test_pred, 0.0)

    return {
        "grid": grid, "gate_grid": np.asarray(gate_grid, dtype=float),
        "g_best": int(best["g"]), "w_best": best["w"],
        "stage1_val_rmse": stage1_val_rmse,
        "y_val": np.asarray(y_va, dtype=float), "s1_val": np.asarray(s1_va, dtype=float),
        "residual_val": np.asarray(residual_va, dtype=float),
        "corrections_val": corrections_va, "resid_r2": resid_r2, "val_rmse": val_rmse,
        "val_pred": np.asarray(best["pred"], dtype=float),
        "y_test": np.asarray(dataset.y_test, dtype=float),
        "s1_test": np.asarray(s1_te, dtype=float),
        "correction_test": np.asarray(correction_te, dtype=float),
        "test_pred": np.asarray(test_pred, dtype=float),
    }
