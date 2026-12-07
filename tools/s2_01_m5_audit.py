"""Stage 2, step 1: build the M5 store x department panel and audit it, WITHOUT fitting
any model and WITHOUT looking at the test block beyond its size and dates.

Checks
  1. structure: 70 units, one row per unit and day, no missing values in the features;
  2. leakage: the sales of one day T are multiplied by 10 in the raw data and the panel is
     rebuilt; every feature of every row dated <= T must be unchanged (only the target of
     day T and the history features of later days may change);
  3. split: dates and sizes of train / validation / test, and the number of 7-day blocks
     in validation (the main gating rule requires at least 10);
  4. descriptives on the TRAINING block only: per unit mean, coefficient of variation,
     share of zero-sales days, mean price, share of weeks without a priced item.

Outputs (results/stage2/): m5_audit.json, m5_units_train_descriptives.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.m5 import build_m5_dataset, build_m5_frame, read_m5_sales  # noqa: E402
from sag.paths import RESULTS                                         # noqa: E402

OUT = RESULTS / "stage2"
LEAK_DAY = "d_1500"


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    sales = read_m5_sales()
    frame = build_m5_frame(sales=sales)
    d = build_m5_dataset(frame)
    df = d.frame
    audit = {"n_rows": len(df), "n_units": int(df.Store.nunique()), "n_dates": int(df.Date.nunique()),
             "first_date": str(df.Date.min().date()), "last_date": str(df.Date.max().date()),
             "features": d.feature_names,
             "rows_per_unit_and_day_unique": bool(not df.duplicated(["Store", "Date"]).any()),
             "missing_values_in_features": int(df[d.feature_names].isna().sum().sum())}

    # leakage test
    s2 = sales.copy()
    s2[LEAK_DAY] = s2[LEAK_DAY] * 10
    f2 = build_m5_frame(sales=s2)
    cal = pd.read_csv(Path(__file__).resolve().parents[1] / "data/raw/m5/calendar.csv")
    T = pd.Timestamp(cal.loc[cal.d == LEAK_DAY, "date"].item())
    cols = [c for c in frame.columns if c not in ("Sales",)]
    a = frame[frame.Date <= T].reset_index(drop=True)
    b = f2[f2.Date <= T].reset_index(drop=True)
    feat_equal = bool(a[cols].equals(b[cols]))
    target_changed = bool((a.Sales != b.Sales).any())
    later_hist_changed = bool((frame[frame.Date > T].Sales_lag1.values != f2[f2.Date > T].Sales_lag1.values).any())
    audit["leakage_test"] = {"day": LEAK_DAY, "date": str(T.date()),
                             "features_up_to_T_unchanged": feat_equal,
                             "target_on_T_changed": target_changed,
                             "history_after_T_changed": later_hist_changed,
                             "passed": feat_equal and target_changed and later_hist_changed}

    # split
    dates = np.sort(df.Date.unique())
    tr_dates = df.Date.iloc[:d.i_train_end].unique()
    va_dates = df.Date.iloc[d.i_train_end:d.i_val_end].unique()
    te_dates = df.Date.iloc[d.i_val_end:].unique()
    audit["split"] = {
        "train": [str(pd.Timestamp(tr_dates.min()).date()), str(pd.Timestamp(tr_dates.max()).date()), len(tr_dates)],
        "validation": [str(pd.Timestamp(va_dates.min()).date()), str(pd.Timestamp(va_dates.max()).date()), len(va_dates)],
        "test": [str(pd.Timestamp(te_dates.min()).date()), str(pd.Timestamp(te_dates.max()).date()), len(te_dates)],
        "rows": [d.i_train_end, d.i_val_end - d.i_train_end, len(df) - d.i_val_end],
        "validation_7day_blocks": int(np.ceil(len(va_dates) / 7)),
        "no_date_split_across_blocks": bool(tr_dates.max() < va_dates.min() and va_dates.max() < te_dates.min())}

    # descriptives on the training block only
    tr = df.iloc[:d.i_train_end]
    desc = tr.groupby(["Store", "store_id", "dept_id"]).agg(
        mean_sales=("Sales", "mean"), sd_sales=("Sales", "std"),
        zero_share=("Sales", lambda s: float((s == 0).mean())),
        mean_price=("Price_mean", "mean"),
        share_weeks_unpriced=("N_items_priced", lambda s: float((s == 0).mean())),
        mean_items_priced=("N_items_priced", "mean")).reset_index()
    desc["cv"] = desc.sd_sales / desc.mean_sales
    desc.to_csv(OUT / "m5_units_train_descriptives.csv", index=False)
    audit["train_descriptives_summary"] = {
        "mean_sales_min_median_max": [float(desc.mean_sales.min()), float(desc.mean_sales.median()), float(desc.mean_sales.max())],
        "cv_min_median_max": [float(desc.cv.min()), float(desc.cv.median()), float(desc.cv.max())],
        "zero_share_max": float(desc.zero_share.max()),
        "units_with_unpriced_weeks": int((desc.share_weeks_unpriced > 0).sum())}
    audit["runtime_min"] = round((time.time() - t0) / 60, 2)
    (OUT / "m5_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
