"""Stage 2, Favorita step 1: build the store x family panel and audit it, WITHOUT fitting any
model and WITHOUT looking at the test block beyond its size and dates.

Checks
  1. structure: series, days, missing feature values, one row per series and day;
  2. leakage: the sales of one day T are multiplied by 10 in the aggregated data and the
     panel is rebuilt; every feature of every row dated <= T must be unchanged;
  3. split: dates and sizes of train / validation / test, 7-day blocks in validation;
  4. earthquake origin for H5 (decision D21): test block of 42 days from 2016-04-16,
     validation the 84 days before it; dates only;
  5. descriptives on the TRAINING block only.

    python tools/s2_11_favorita_audit.py

Outputs (results/stage2/): favorita_audit.json, favorita_units_train_descriptives.csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.favorita import AGG, build_favorita_dataset, build_favorita_frame  # noqa: E402
from sag.paths import RESULTS                                               # noqa: E402

OUT = RESULTS / "stage2"
LEAK_DATE = pd.Timestamp("2015-03-10")
EQ_DATE = pd.Timestamp("2016-04-16")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    agg = pd.read_csv(AGG, parse_dates=["date"])
    frame, info = build_favorita_frame(agg=agg)
    d, keep_info = build_favorita_dataset(frame)
    df = d.frame
    audit = {**info, **keep_info, "n_rows": len(df), "n_series": int(df.Store.nunique()),
             "first_date": str(df.Date.min().date()), "last_date": str(df.Date.max().date()),
             "features": d.feature_names,
             "rows_per_series_and_day_unique": bool(not df.duplicated(["Store", "Date"]).any()),
             "missing_values_in_features": int(df[d.feature_names].isna().sum().sum())}

    a2 = agg.copy()
    a2.loc[a2.date == LEAK_DATE, ["sales", "n_promo"]] *= 10
    f2, _ = build_favorita_frame(agg=a2)
    cols = [c for c in frame.columns if c not in ("sales", "Sales", "n_items", "n_promo", "n_promo_known")]
    x = frame[frame.Date <= LEAK_DATE].sort_values(["Store", "Date"]).reset_index(drop=True)
    y = f2[f2.Date <= LEAK_DATE].sort_values(["Store", "Date"]).reset_index(drop=True)
    feat_equal = bool(x[cols].equals(y[cols]))
    later = frame[frame.Date == LEAK_DATE + pd.Timedelta(days=1)].sort_values("Store")
    later2 = f2[f2.Date == LEAK_DATE + pd.Timedelta(days=1)].sort_values("Store")
    audit["leakage_test"] = {"date": str(LEAK_DATE.date()), "features_up_to_T_unchanged": feat_equal,
                             "target_on_T_changed": bool((x.Sales.values != y.Sales.values).any()),
                             "history_on_T_plus_1_changed": bool((later.Sales_lag1.values != later2.Sales_lag1.values).any()),
                             "promo_lag_on_T_plus_1_changed": bool((later.Promo_lag1.values != later2.Promo_lag1.values).any())}
    lt = audit["leakage_test"]
    lt["passed"] = lt["features_up_to_T_unchanged"] and lt["target_on_T_changed"] and lt["history_on_T_plus_1_changed"]

    tr = df.iloc[:d.i_train_end]; va = df.iloc[d.i_train_end:d.i_val_end]; te = df.iloc[d.i_val_end:]
    span = lambda b: [str(b.Date.min().date()), str(b.Date.max().date()), int(b.Date.nunique())]
    audit["split"] = {"train": span(tr), "validation": span(va), "test": span(te),
                      "rows": [len(tr), len(va), len(te)],
                      "validation_7day_blocks": int(np.ceil(va.Date.nunique() / 7))}
    eq_val_start = EQ_DATE - pd.Timedelta(days=84)
    audit["earthquake_origin"] = {"validation": [str(eq_val_start.date()), str((EQ_DATE - pd.Timedelta(days=1)).date())],
                                  "test": [str(EQ_DATE.date()), str((EQ_DATE + pd.Timedelta(days=41)).date())],
                                  "earlier_origins_test_starts": [str((EQ_DATE - pd.Timedelta(days=42 * j)).date()) for j in (1, 2, 3)]}
    desc = tr.groupby(["Store", "store_nbr", "family"]).agg(
        mean_sales=("Sales", "mean"), sd_sales=("Sales", "std"),
        zero_share=("Sales", lambda s: float((s == 0).mean()))).reset_index()
    desc["cv"] = desc.sd_sales / desc.mean_sales
    desc.to_csv(OUT / "favorita_units_train_descriptives.csv", index=False)
    audit["train_descriptives_summary"] = {
        "mean_sales_min_median_max": [float(desc.mean_sales.min()), float(desc.mean_sales.median()), float(desc.mean_sales.max())],
        "cv_min_median_max": [float(desc.cv.min()), float(desc.cv.median()), float(desc.cv.max())],
        "zero_share_median_max": [float(desc.zero_share.median()), float(desc.zero_share.max())],
        "n_families": int(desc.family.nunique()), "n_stores": int(desc.store_nbr.nunique())}
    audit["runtime_min"] = round((time.time() - t0) / 60, 2)
    (OUT / "favorita_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
