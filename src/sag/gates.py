"""Residual-signal statistics and gating rules evaluated on saved validation traces.

All functions work on the components kept by `sag.trace.trace_arlrx`:
  residual_val  r   = y_val - stage-one validation prediction
  correction_val c  = stage-two validation prediction of r
R2res (as in AR-LRX)       = 1 - sum((r - c)^2) / sum((r - mean r)^2)
R2res, uncentred (K10)     = 1 - sum((r - c)^2) / sum(r^2)   (gain over a zero correction)
"""
from __future__ import annotations

import numpy as np


def r2res(r: np.ndarray, c: np.ndarray) -> float:
    sst = float(np.sum((r - r.mean()) ** 2))
    return 1.0 - float(np.sum((r - c) ** 2)) / sst if sst > 0 else np.nan


def r2res_uncentred(r: np.ndarray, c: np.ndarray) -> float:
    s0 = float(np.sum(r ** 2))
    return 1.0 - float(np.sum((r - c) ** 2)) / s0 if s0 > 0 else np.nan


def _cell_stats(r, c, cell, size=None):
    """Per-cell sufficient statistics: n, sum r, sum r^2, sum (r-c)^2."""
    m = size or int(cell.max()) + 1
    return np.stack([np.bincount(cell, minlength=m).astype(float),
                     np.bincount(cell, r, minlength=m), np.bincount(cell, r * r, minlength=m),
                     np.bincount(cell, (r - c) ** 2, minlength=m)])


def _r2_from(stats, centred=True):
    n, s1, s2, sse = stats
    sst = s2 - s1 ** 2 / n if centred else s2
    return 1.0 - sse / sst


def bootstrap_r2res_series(r, c, block: int, n_boot: int, rng) -> tuple:
    """Block bootstrap of R2res for one time series (non-overlapping blocks of `block`).
    Returns (centred, uncentred) replicate arrays from the same resamples."""
    blk = np.arange(len(r)) // block
    st = _cell_stats(r, c, blk)                         # 4 x B
    B = st.shape[1]
    w = rng.multinomial(B, np.full(B, 1.0 / B), size=n_boot).astype(float)   # n_boot x B
    rep = (w @ st.T).T
    return _r2_from(rep), _r2_from(rep, centred=False)


def bootstrap_r2res_panel(r, c, unit, day, block: int, n_boot: int, rng) -> tuple:
    """Two-dimensional bootstrap of R2res for a panel: units x blocks of `block` days,
    units and time blocks resampled independently (as in the AR-LRX inference).
    Returns (centred, uncentred) replicate arrays from the same resamples."""
    u = np.unique(unit, return_inverse=True)[1]
    b = (day - day.min()) // block
    U, B = u.max() + 1, b.max() + 1
    st = _cell_stats(r, c, u * B + b, size=U * B).reshape(4, U, B)
    wu = rng.multinomial(U, np.full(U, 1.0 / U), size=n_boot).astype(float)   # n_boot x U
    wb = rng.multinomial(B, np.full(B, 1.0 / B), size=n_boot).astype(float)   # n_boot x B
    out = np.empty((4, n_boot))
    for k in range(4):
        out[k] = np.sum((wu @ st[k]) * wb, axis=1)
    return _r2_from(out), _r2_from(out, centred=False)


def predict_at(s1, corr, w, clip=True):
    p = s1 + w * corr
    return np.maximum(p, 0.0) if clip else p
