"""Multi-origin gate per series and at panel level (RQ3, H4, H5).

Plan: working file, section 1J step 3; pre-registration section 6 (multi-origin gate)
and section 9 (H4, H5); decisions D9 and D25. The gate definitions are those of the
development analysis `tools/s1e_multi_origin.py`, applied per series.

Input: for one dataset, split family and first stage, the traces of the origins ordered
from the latest (k = 0) to the earliest (k = K-1), and the per-series decisions of
`sag.series_gate.series_decisions` for each origin (or the panel-level decisions of
`panel_decision` with panel=True). Origins are made by `sag.origins`.

At origin k the following blocks are already in the past for a series i:
  * the validation block of origin k and of every earlier origin j > k;
  * the test block of every earlier origin j > k (it ends before origin k's test block
    starts).
Each block is scored with its own origin's stage-one prediction and stage-two correction
(the configuration selected on that origin's panel), as the ratio RMSE(w) / RMSE(w = 0)
on the model scale, so that blocks of different scale weigh equally.

Gates (w applied to origin k's test block of series i with origin k's correction):
  single        w*_i of origin k (AR-LRX scalar gate at series level; checked against
                `series_decisions`)
  mo_val_mean   argmin over w of the mean ratio across the validation blocks j = k..K-1
  mo_val_worst  argmin over w of the largest of those ratios
  mo_bt_mean    argmin over w of the mean ratio across origin k's validation block and the
                test blocks of origins j > k (rolling backtest)
  main          frozen main rule (`sa_main` of origin k), single-block w*_i
  main_mo       main rule decides on/off (A); when on, w = mo_val_mean (B)   [A+B, D9]
First grid value wins ties throughout.

Series present at only some origins (a store that opens late): at origin k a series
needs its own validation block (otherwise it has no decision at origin k, as in
`series_decisions`); earlier blocks it lacks are simply not used, and the number of
blocks used is recorded. A block whose RMSE at w = 0 is zero has no ratio and is not used
(counted). Origin K-1 has no earlier block, so every multi-origin gate equals `single`.

Outcomes per (origin, series) come from `series_gate._test_outcomes`: test RMSE, change
against stage one, regret against the best gate weight on the test block, decision
correctness (oracle: w*_i beats w = 0 on the test block), on the model and original scale.
Stability (H4): `stability` gives per series and gate the SD of w across the origins
(population SD, as Stage 1e) and whether the on/off decision is the same at all of them.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from sag import series_gate as SG

GATES = ["single", "mo_val_mean", "mo_val_worst", "mo_bt_mean", "main", "main_mo"]


def _ratio(curve):
    if curve is None or not np.isfinite(curve[0]) or curve[0] <= 0:
        return None
    return curve / curve[0]


def _unit_table(dec, panel: bool) -> pd.DataFrame:
    if panel:
        return pd.DataFrame([{"series": 0, "w_star": float(dec["w_star"]), "sa_main_w": float(dec["sa_main_w"])}])
    return dec[["series", "w_star", "sa_main_w"]]


def multi_origin_decisions(traces: Sequence[Mapping], decisions: Sequence, *, panel: bool = False,
                           inverse: Optional[Callable] = np.expm1, clip: bool = True) -> pd.DataFrame:
    """One row per (origin k, series). `traces[k]`, `decisions[k]` belong to origin k,
    k = 0 the latest. With panel=True, `decisions[k]` is a `panel_decision` dict and the
    whole panel is one unit (series = 0)."""
    K = len(traces)
    if len(decisions) != K:
        raise ValueError("one decisions table per origin")
    grids = [np.asarray(t["gate_grid"], float) for t in traces]
    if any(not np.array_equal(g, grids[0]) for g in grids):
        raise ValueError("gate grids differ between origins")
    grid = grids[0]
    curves = [SG.series_curves(t, panel=panel, clip=clip) for t in traces]
    rows = []
    for k in range(K):
        units = _unit_table(decisions[k], panel)
        for s, w_star, w_main in units.itertuples(index=False):
            s = int(s)
            cur_k = curves[k].get(s)
            if cur_k is None or cur_k["val"] is None or cur_k["test"] is None:
                raise ValueError(f"origin {k}, series {s}: decided series without curves")
            val, skipped = [], 0
            for j in range(k, K):
                c = curves[j].get(s)
                r = _ratio(None if c is None else c["val"])
                if r is None:
                    if j == k:
                        raise ValueError(f"origin {k}, series {s}: no validation ratio")
                    skipped += c is not None and c["val"] is not None
                    continue
                val.append(r)
            past_test = []
            for j in range(k + 1, K):
                c = curves[j].get(s)
                r = _ratio(None if c is None else c["test"])
                if r is not None:
                    past_test.append(r)
            w_single = float(grid[int(np.argmin(val[0]))])
            if not np.isclose(w_single, w_star):
                raise ValueError(f"origin {k}, series {s}: single-block w {w_single} != w* {w_star}")
            w = {"single": w_single,
                 "mo_val_mean": float(grid[int(np.argmin(np.mean(val, axis=0)))]),
                 "mo_val_worst": float(grid[int(np.argmin(np.max(val, axis=0)))]),
                 "mo_bt_mean": float(grid[int(np.argmin(np.mean([val[0]] + past_test, axis=0)))]),
                 "main": float(w_main)}
            w["main_mo"] = w["mo_val_mean"] if w["main"] > 0 else 0.0
            y, s1, c = cur_k["test_rows"]
            out = SG._test_outcomes(y, s1, c, grid, w_single, w, inverse, clip)
            row = {"origin": k, "series": s, "n_val_blocks_used": len(val),
                   "n_val_blocks_zero_rmse": int(skipped), "n_past_test_blocks": len(past_test),
                   "n_test": len(y)}
            row.update({f"{g}_w": v for g, v in w.items()})
            row.update(out)
            rows.append(row)
    return pd.DataFrame(rows)


def stability(df: pd.DataFrame, origins: Optional[Sequence[int]] = None, gates=GATES) -> pd.DataFrame:
    """Per series and gate over the given origins (default: all in `df`), for series present
    at every one of them: SD of w (ddof = 0) and whether on/off is the same at all origins."""
    origins = sorted(df.origin.unique()) if origins is None else list(origins)
    sub = df[df.origin.isin(origins)]
    full = sub.groupby("series").origin.nunique()
    keep = full[full == len(origins)].index
    sub = sub[sub.series.isin(keep)]
    out = []
    for g in gates:
        piv = sub.pivot(index="series", columns="origin", values=f"{g}_w")[origins]
        out.append(pd.DataFrame({"series": piv.index, "gate": g, "n_origins": len(origins),
                                 "sd_w": piv.std(axis=1, ddof=0).to_numpy(),
                                 "same_onoff": ((piv > 0).nunique(axis=1) == 1).to_numpy()}))
    return pd.concat(out, ignore_index=True)


def summary(df: pd.DataFrame, sfx: str = "_orig", origins: Optional[Sequence[int]] = None,
            gates=GATES) -> pd.DataFrame:
    """Per gate over the (origin, series) rows of the given origins, with the stability of
    the series present at all of them (as `tools/s1e_multi_origin.py` reports)."""
    origins = sorted(df.origin.unique()) if origins is None else list(origins)
    sub = df[df.origin.isin(origins)]
    st = stability(df, origins, gates)
    out = []
    for g in gates:
        chg = sub[f"{g}_chg_vs_s1_pct{sfx}"]
        sg = st[st.gate == g]
        out.append({"gate": g, "n": len(sub), "n_correction_used": int((sub[f"{g}_w"] > 0).sum()),
                    "mean_chg_vs_s1_pct": chg.mean(), "worst_chg_vs_s1_pct": chg.max(),
                    "n_worse_than_s1": int((chg > 1e-12).sum()),
                    "mean_regret_pct": sub[f"{g}_regret_pct{sfx}"].mean(),
                    "n_series_all_origins": len(sg),
                    "share_same_onoff_all_origins": float(sg.same_onoff.mean()) if len(sg) else np.nan,
                    "mean_sd_w_across_origins": float(sg.sd_w.mean()) if len(sg) else np.nan})
    return pd.DataFrame(out)
