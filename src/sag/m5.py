"""M5 builder: daily unit sales aggregated to store x department (70 series).

Design (fixed before any model is fitted on M5; see docs/decision_log.md):
  * unit = store x department (10 stores x 7 departments), target = daily unit sales
    summed over the department's items, log1p transformed as for Rossmann;
  * every calendar day is kept (the series are regularly spaced; days with zero sales,
    e.g. 25 December, stay in the data), unlike Rossmann where closed days were removed;
  * history features as in Rossmann V3: Sales_lag1 and Sales_roll7 (mean of the previous
    7 days), per unit, computed from the past only;
  * calendar and planned covariates, known before the forecast day: day of week, day of
    month, month, SNAP day of the store's state, event-type indicators, the department's
    mean sell price for that week and the number of the department's items with a price
    that week (assortment size). Weekly M5 prices are published ahead of the sales they
    apply to (they are given for the evaluation period as well);
  * structural keys for the AR-LRX structural first stage, named as AR-LRX expects:
    Store = unit index, DayOfWeek, Promo = SNAP day of the store's state;
  * chronological 70/15/15 split by date (protocol.chrono_split_bounds), the first
    7 days dropped once because of the history features;
  * history features are put on the log1p scale of the target (Rossmann V3 kept them on
    the original scale); this only matters for the linear first stage.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sag.paths import ROOT, use_arlrx

use_arlrx()
from src.experiments import protocol as P   # noqa: E402

RAW = ROOT / "data" / "raw" / "m5"
EVENT_TYPES = ("Cultural", "National", "Religious", "Sporting")


def read_m5_sales(raw: Path = RAW) -> pd.DataFrame:
    return pd.read_csv(raw / "sales_train_evaluation.csv")


def build_m5_frame(raw: Path = RAW, sales: pd.DataFrame | None = None) -> pd.DataFrame:
    """`sales` may be passed in (used by the leakage test); otherwise it is read from disk."""
    cal = pd.read_csv(raw / "calendar.csv", parse_dates=["date"])
    sales = read_m5_sales(raw) if sales is None else sales
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    agg = sales.groupby(["store_id", "dept_id"], sort=True)[day_cols].sum()
    long = (agg.stack().rename("Sales").reset_index()
            .rename(columns={"level_2": "d"}))
    long = long.merge(cal, on="d", how="left")

    prices = pd.read_csv(raw / "sell_prices.csv")
    prices["dept_id"] = prices["item_id"].str.rsplit("_", n=1).str[0]
    pw = (prices.groupby(["store_id", "dept_id", "wm_yr_wk"])["sell_price"]
          .agg(Price_mean="mean", N_items_priced="size").reset_index())
    long = long.merge(pw, on=["store_id", "dept_id", "wm_yr_wk"], how="left")

    units = long[["store_id", "dept_id"]].drop_duplicates().sort_values(["store_id", "dept_id"])
    units["Store"] = np.arange(len(units))
    long = long.merge(units, on=["store_id", "dept_id"], how="left")
    long["store_code"] = long["store_id"].astype("category").cat.codes
    long["dept_code"] = long["dept_id"].astype("category").cat.codes
    long["state"] = long["store_id"].str.split("_").str[0]
    long["Promo"] = np.select([long.state == "CA", long.state == "TX", long.state == "WI"],
                              [long.snap_CA, long.snap_TX, long.snap_WI]).astype(int)
    long["DayOfWeek"] = long["wday"].astype(int)
    long["DayOfMonth"] = long["date"].dt.day
    long["Month"] = long["date"].dt.month
    for t in EVENT_TYPES:
        long[f"Event_{t}"] = ((long.event_type_1 == t) | (long.event_type_2 == t)).astype(int)
    long["Date"] = long["date"]
    long = long.sort_values(["Store", "Date"]).reset_index(drop=True)
    g = long.groupby("Store", sort=False)["Sales"]
    long["Sales_lag1"] = g.shift(1)
    long["Sales_roll7"] = g.shift(1).rolling(7).mean().reset_index(level=0, drop=True)
    keep = ["Date", "Store", "store_id", "dept_id", "store_code", "dept_code", "Sales",
            "Sales_lag1", "Sales_roll7", "DayOfWeek", "DayOfMonth", "Month", "Promo",
            "Price_mean", "N_items_priced"] + [f"Event_{t}" for t in EVENT_TYPES]
    long = long[keep]
    long = long.dropna(subset=["Sales_lag1", "Sales_roll7"]).reset_index(drop=True)
    return long.sort_values(["Date", "Store"]).reset_index(drop=True)


FEATURES = ["Store", "store_code", "dept_code", "DayOfWeek", "DayOfMonth", "Month", "Promo",
            "Price_mean", "N_items_priced", "Sales_lag1", "Sales_roll7"] + [f"Event_{t}" for t in EVENT_TYPES]


def build_m5_dataset(frame: pd.DataFrame, ratios=P.SPLIT_RATIOS) -> "P.PanelDataset":
    df = frame.copy()
    df["Sales_log"] = np.log1p(df["Sales"])
    for c in ("Sales_lag1", "Sales_roll7"):
        df[c] = np.log1p(df[c])        # history on the same scale as the target
    df["Price_mean"] = df["Price_mean"].fillna(0.0)   # no priced item that week
    df["N_items_priced"] = df["N_items_priced"].fillna(0).astype(int)
    dates = np.sort(df["Date"].unique())
    i_tr, i_va = P.chrono_split_bounds(len(dates), ratios)
    i_train_end = int((df["Date"] < dates[i_tr]).sum())
    i_val_end = int((df["Date"] < dates[i_va]).sum())
    features = [c for c in FEATURES if df[c].nunique(dropna=False) > 1]
    return P.PanelDataset(name="m5", feature_set="store_dept", feature_names=features,
                          frame=df, i_train_end=i_train_end, i_val_end=i_val_end,
                          target_col="Sales_log")
