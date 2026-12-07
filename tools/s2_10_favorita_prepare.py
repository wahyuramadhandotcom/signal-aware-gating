"""Stage 2, Favorita step 0: unpack, fix with SHA-256, and aggregate to store x family x day.

The Favorita data may be used for academic research but must not be redistributed
(competition rules, sections 7A and 7B); everything stays under data/raw/favorita/
(git-ignored). Only data/manifests/favorita.sha256 is tracked.

Steps (each skipped when its output already exists, so the script can be re-run):
  1. extract the eight .7z archives from the Kaggle zip and unpack them to CSV;
  2. SHA-256 of the zip, the archives and the CSV files -> data/manifests/favorita.sha256;
  3. stream train.csv (about 125 million rows) in chunks and aggregate, per store, product
     family (items.csv) and date: unit sales (returns included, as recorded), number of
     item rows, number of items on promotion and number with a known promotion flag
     -> data/raw/favorita/derived/store_family_daily.csv.gz (its SHA-256 is added).
No model is fitted and no statistic of any test period is computed.

    pip install py7zr==1.1.4        (once)
    python tools/s2_10_favorita_prepare.py

Expected runtime on the reference machine: about 10 to 20 minutes, mostly for train.csv.
"""
from __future__ import annotations

import hashlib
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "favorita"
ZIP = RAW / "favorita-grocery-sales-forecasting.zip"
ARC = RAW / "7z"
DER = RAW / "derived"
AGG = DER / "store_family_daily.csv.gz"
MANIFEST = ROOT / "data" / "manifests" / "favorita.sha256"
CSVS = ["holidays_events.csv", "items.csv", "oil.csv", "sample_submission.csv", "stores.csv",
        "test.csv", "train.csv", "transactions.csv"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack():
    import py7zr
    ARC.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        for name in z.namelist():
            if not (ARC / name).exists():
                z.extract(name, ARC)
    tmp = RAW / "_unpack_tmp"
    for name in CSVS:
        if (RAW / name).exists():
            continue
        log(f"unpacking {name}")
        tmp.mkdir(exist_ok=True)
        with py7zr.SevenZipFile(ARC / f"{name}.7z", "r") as a:
            a.extractall(tmp)
        (tmp / name).replace(RAW / name)          # appears only once complete


def aggregate():
    DER.mkdir(parents=True, exist_ok=True)
    fam = pd.read_csv(RAW / "items.csv").set_index("item_nbr")["family"]
    parts, n = [], 0
    reader = pd.read_csv(RAW / "train.csv", usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"],
                         dtype={"store_nbr": "int16", "item_nbr": "int32", "unit_sales": "float64",
                                "onpromotion": "object"}, chunksize=5_000_000)
    for chunk in reader:
        n += len(chunk)
        chunk["family"] = chunk["item_nbr"].map(fam)
        if chunk["family"].isna().any():
            raise RuntimeError("item without family in items.csv")
        promo = chunk["onpromotion"].map({"True": 1, "False": 0, True: 1, False: 0})
        chunk["promo"] = promo
        chunk["promo_known"] = promo.notna().astype("int8")
        g = chunk.groupby(["store_nbr", "family", "date"]).agg(
            sales=("unit_sales", "sum"), n_items=("item_nbr", "size"),
            n_promo=("promo", "sum"), n_promo_known=("promo_known", "sum"))
        parts.append(g)
        log(f"rows read: {n:,}")
    agg = pd.concat(parts).groupby(level=[0, 1, 2]).sum().reset_index()
    part = AGG.with_name(AGG.name + ".part")
    agg.to_csv(part, index=False, compression="gzip")
    part.replace(AGG)                              # appears only once complete
    log(f"aggregated rows: {len(agg):,} ({n:,} train rows)")


def manifest():
    files = [ZIP] + sorted(ARC.glob("*.7z")) + [RAW / c for c in CSVS] + [AGG]
    lines = [f"{sha256(p)}  {p.relative_to(RAW).as_posix()}" for p in files]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log(f"wrote {MANIFEST.relative_to(ROOT)} ({len(lines)} files)")


def main():
    log("start")
    unpack()
    if not AGG.exists():
        aggregate()
    manifest()
    log("done")


if __name__ == "__main__":
    sys.exit(main())
