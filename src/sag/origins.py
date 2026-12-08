"""Forecast origins for the panels (M5, Favorita).

Decisions D18 and D21; pre-registration section 4. The construction copies
`rossmann_origin_dataset` of the pinned exp07 script (external/arlrx/tools/
exp07_rolling_origin.py): for an origin whose test block ends on `test_end`,
  test block        the TEST_DAYS calendar days ending on test_end,
  validation block  the VAL_DAYS days before the test block (12 blocks of 7 days),
  training block    every earlier day (expanding window),
and every later day is dropped. Rolling origins: origin k (0 = latest) ends TEST_DAYS * k
days before the last date of the data. Earthquake origins (Favorita, H5): origin 0 has the
test block that starts on 2016-04-16; origins 1 to 3 step back TEST_DAYS days each.

The series kept in a dataset are those of the builder (for Favorita, the zero-share
exclusion of D21a on the primary training block); origins do not re-select series.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

TEST_DAYS = 42
VAL_DAYS = 84
N_ORIGINS = 4
EQ_TEST_START = pd.Timestamp("2016-04-16")


def origin_dataset(d, test_end, test_days: int = TEST_DAYS, val_days: int = VAL_DAYS) -> Tuple[object, Dict]:
    dates = pd.to_datetime(d.frame[d.date_col])
    if not dates.is_monotonic_increasing:
        raise ValueError("rows must be sorted by date")
    test_end = pd.Timestamp(test_end)
    test_start = test_end - pd.Timedelta(days=test_days - 1)
    val_start = test_start - pd.Timedelta(days=val_days)
    keep = (dates <= test_end).to_numpy()
    fr = d.frame.loc[keep].reset_index(drop=True)
    dd = pd.to_datetime(fr[d.date_col])
    if not (dd.min() < val_start and dd.max() == test_end):
        raise ValueError(f"origin ending {test_end.date()} does not fit the data")
    ds = dataclasses.replace(d, frame=fr, i_train_end=int((dd < val_start).sum()),
                             i_val_end=int((dd < test_start).sum()))
    meta = {"train_end": str((val_start - pd.Timedelta(days=1)).date()), "val_start": str(val_start.date()),
            "test_start": str(test_start.date()), "test_end": str(test_end.date())}
    return ds, meta


def origins_ending(d, first_test_end, n: int = N_ORIGINS, step: int = TEST_DAYS, **kw) -> List[Tuple[object, Dict]]:
    """Origin k = 0..n-1 ends `step * k` days before `first_test_end`."""
    first = pd.Timestamp(first_test_end)
    out = []
    for k in range(n):
        ds, meta = origin_dataset(d, first - pd.Timedelta(days=step * k), **kw)
        out.append((ds, {"origin": k, **meta}))
    return out


def rolling_origins(d, n: int = N_ORIGINS) -> List[Tuple[object, Dict]]:
    return origins_ending(d, pd.to_datetime(d.frame[d.date_col]).max(), n)


def earthquake_origins(d, n: int = N_ORIGINS) -> List[Tuple[object, Dict]]:
    return origins_ending(d, EQ_TEST_START + pd.Timedelta(days=TEST_DAYS - 1), n)


def training_block_only(d):
    """The dataset restricted to its training block (for pseudo-split checks, D22)."""
    fr = d.frame.iloc[:d.i_train_end].reset_index(drop=True)
    return dataclasses.replace(d, frame=fr, i_train_end=len(fr), i_val_end=len(fr))
