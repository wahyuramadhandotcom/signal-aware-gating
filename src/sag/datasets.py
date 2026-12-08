"""Dataset loading for the runner (plan section 1J step 5, D27).

`load_dataset` gives the same PanelDataset as `tools/s2_31_ets_panel_pseudo.build`
(checked by `tools/s3_00_runner_check.py`); `pseudo_primary` gives the same pseudo split
as `tools/s2_20_runtime_pilot.pseudo` (the training block re-split 70/15/15 by date).
"""
from __future__ import annotations

import dataclasses
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sag.trace import P


def load_dataset(name: str, store_ids: Optional[Sequence[int]] = None) -> Tuple[object, Optional[list]]:
    if name == "m5":
        if store_ids:
            raise ValueError("store subsets are for Favorita smoke tests only")
        from sag.m5 import build_m5_dataset, build_m5_frame
        return build_m5_dataset(build_m5_frame()), None
    if name != "favorita":
        raise ValueError(name)
    from sag.favorita import AGG, build_favorita_dataset, build_favorita_frame
    agg = pd.read_csv(AGG, parse_dates=["date"])
    chosen = None
    if store_ids:
        chosen = sorted(int(s) for s in store_ids)
        agg = agg[agg.store_nbr.isin(chosen)]
    frame, _ = build_favorita_frame(agg=agg)
    d, _ = build_favorita_dataset(frame)
    return d, chosen


def pseudo_primary(d):
    """Training block only, re-split 70/15/15 by date (D22)."""
    fr = d.frame.iloc[:d.i_train_end].reset_index(drop=True)
    dates = np.sort(fr["Date"].unique())
    i_tr, i_va = P.chrono_split_bounds(len(dates), P.SPLIT_RATIOS)
    return dataclasses.replace(d, frame=fr, i_train_end=int((fr.Date < dates[i_tr]).sum()),
                               i_val_end=int((fr.Date < dates[i_va]).sum()))
