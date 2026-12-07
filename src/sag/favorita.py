"""Favorita builder: daily unit sales aggregated to store x product family.

Design (fixed before any model is fitted on Favorita; decision D21):
  * unit = store x family; every calendar day from the store's first day with sales to
    2017-08-15 is kept, days without any recorded sale get 0 (train.csv records only items
    that sold); 25 December (all stores closed) is kept with 0 and Closed = 1;
  * a series is excluded when more than half of its training-block days have zero sales
    (intermittent demand belongs to another study); the count is reported;
  * target log1p(max(sales, 0)) (returns can make a family-day total negative; counted);
  * history: Sales_lag1, Sales_roll7 (previous 7 days), on the log1p scale;
  * promotion: train.csv carries the promotion flag only for items that sold, so a
    same-day promotion feature would reveal which items sold (leakage). Only the previous
    day's number of promoted items is used (Promo_lag1);
  * calendar and planned covariates: day of week, day of month, month, public-sector
    payday (15th and last day of month), holiday applying to the store (national, regional
    by state, local by city; transferred holidays moved to their actual day; "Work Day"
    counted as a working day), Closed, oil price of the previous available day,
    store type and cluster codes, store and family codes;
  * `transactions` is not used (store traffic of the forecast day is unknown in advance;
    the Rossmann `Customers` lesson);
  * structural keys as AR-LRX expects: Store = series index, DayOfWeek,
    Promo = holiday applying to the store (the holiday indicator enters the features
    once, as Promo);
  * chronological 70/15/15 split by date; the first 7 days of each series dropped once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sag.paths import ROOT, use_arlrx

use_arlrx()
from src.experiments import protocol as P   # noqa: E402

RAW = ROOT / "data" / "raw" / "favorita"
AGG = RAW / "derived" / "store_family_daily.csv.gz"
END = pd.Timestamp("2017-08-15")


def holidays_for_stores(raw: Path, stores: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    h = pd.read_csv(raw / "holidays_events.csv", parse_dates=["date"])
    h = h[~h["transferred"]]                                   # moved away from this date
    off = h[h["type"] != "Work Day"]                           # Holiday, Transfer, Additional, Bridge, Event
    nat = set(off.loc[off.locale == "National", "date"])
    reg = off[off.locale == "Regional"].groupby("locale_name")["date"].apply(set).to_dict()
    loc = off[off.locale == "Local"].groupby("locale_name")["date"].apply(set).to_dict()
    rows = []
    for _, s in stores.iterrows():
        dset = nat | reg.get(s["state"], set()) | loc.get(s["city"], set())
        rows.append(pd.DataFrame({"store_nbr": s["store_nbr"], "Date": dates,
                                  "Holiday": dates.isin(dset).astype(int)}))
    return pd.concat(rows, ignore_index=True)


def build_favorita_frame(raw: Path = RAW, agg: pd.DataFrame | None = None):
    """Returns (frame, info). `agg` may be passed in (used by the leakage test)."""
    if agg is None:
        agg = pd.read_csv(raw / "derived" / "store_family_daily.csv.gz", parse_dates=["date"])
    stores = pd.read_csv(raw / "stores.csv")
    oil = pd.read_csv(raw / "oil.csv", parse_dates=["date"])
    dates = pd.date_range(agg["date"].min(), END, freq="D")
    opening = agg[agg.sales > 0].groupby("store_nbr")["date"].min()
    units = agg[["store_nbr", "family"]].drop_duplicates().sort_values(["store_nbr", "family"])
    grid = units.merge(pd.DataFrame({"date": dates}), how="cross")
    grid = grid.merge(opening.rename("opening"), on="store_nbr")
    grid = grid[grid.date >= grid.opening].drop(columns="opening")
    df = grid.merge(agg, on=["store_nbr", "family", "date"], how="left")
    df[["sales", "n_items", "n_promo", "n_promo_known"]] = df[["sales", "n_items", "n_promo", "n_promo_known"]].fillna(0)
    df = df.rename(columns={"date": "Date"}).sort_values(["store_nbr", "family", "Date"]).reset_index(drop=True)
    info = {"n_negative_family_days": int((df.sales < 0).sum())}
    df["Sales"] = df["sales"].clip(lower=0)

    g = df.groupby(["store_nbr", "family"], sort=False)
    df["Sales_lag1"] = g["Sales"].shift(1)
    df["Sales_roll7"] = g["Sales"].transform(lambda s: s.shift(1).rolling(7).mean())   # per series
    df["Promo_lag1"] = g["n_promo"].shift(1)

    oil = oil.set_index("date")["dcoilwtico"].reindex(pd.date_range(oil.date.min(), END, freq="D"))
    oil_prev = oil.ffill().shift(1)                              # last value strictly before day t
    df["Oil_lag1"] = df["Date"].map(oil_prev)
    hol = holidays_for_stores(raw, stores, dates)
    df = df.merge(hol, on=["store_nbr", "Date"], how="left")
    df = df.merge(stores[["store_nbr", "type", "cluster"]], on="store_nbr", how="left")
    df["store_type_code"] = df["type"].astype("category").cat.codes
    df["cluster"] = df["cluster"].astype(int)
    df["DayOfWeek"] = df["Date"].dt.dayofweek + 1
    df["DayOfMonth"] = df["Date"].dt.day
    df["Month"] = df["Date"].dt.month
    df["Payday"] = ((df.DayOfMonth == 15) | df["Date"].dt.is_month_end).astype(int)
    df["Closed"] = ((df.Month == 12) & (df.DayOfMonth == 25)).astype(int)
    df["Promo"] = df["Holiday"]
    df["store_code"] = df["store_nbr"].astype(int)
    df["family_code"] = df["family"].astype("category").cat.codes
    keys = df[["store_nbr", "family"]].drop_duplicates().reset_index(drop=True)
    keys["Store"] = np.arange(len(keys))
    df = df.merge(keys, on=["store_nbr", "family"], how="left")
    df = df.dropna(subset=["Sales_lag1", "Sales_roll7", "Promo_lag1", "Oil_lag1"]).reset_index(drop=True)
    return df.sort_values(["Date", "Store"]).reset_index(drop=True), info


FEATURES = ["Store", "store_code", "family_code", "store_type_code", "cluster", "DayOfWeek",
            "DayOfMonth", "Month", "Payday", "Closed", "Promo", "Promo_lag1",
            "Oil_lag1", "Sales_lag1", "Sales_roll7"]


def build_favorita_dataset(frame: pd.DataFrame, ratios=P.SPLIT_RATIOS, max_zero_share: float = 0.5):
    df = frame.copy()
    dates = np.sort(df["Date"].unique())
    i_tr, i_va = P.chrono_split_bounds(len(dates), ratios)
    d_tr_end, d_va_end = dates[i_tr], dates[i_va]
    train = df[df.Date < d_tr_end]
    zero_share = train.groupby("Store")["Sales"].apply(lambda s: float((s == 0).mean()))
    keep = zero_share[zero_share <= max_zero_share].index
    excluded = int((zero_share > max_zero_share).sum()) + int(df.Store.nunique() - zero_share.size)
    df = df[df.Store.isin(keep)].reset_index(drop=True)
    df["Sales_log"] = np.log1p(df["Sales"])
    for c in ("Sales_lag1", "Sales_roll7"):
        df[c] = np.log1p(df[c])
    i_train_end = int((df["Date"] < d_tr_end).sum())
    i_val_end = int((df["Date"] < d_va_end).sum())
    features = [c for c in FEATURES if df[c].nunique(dropna=False) > 1]
    ds = P.PanelDataset(name="favorita", feature_set="store_family", feature_names=features,
                        frame=df, i_train_end=i_train_end, i_val_end=i_val_end, target_col="Sales_log")
    return ds, {"n_series_excluded_zero_share": excluded, "n_series_kept": int(len(keep))}
