"""Stage 2, step 0: unpack the official M5 files and fix them with SHA-256.

The M5 data may be used for academic research but must not be redistributed (Kaggle
competition rules, sections 7A and 7B). They therefore stay in data/raw/m5/ (git-ignored);
only the manifest data/manifests/m5.sha256 is tracked, so that anyone who downloads the
files from Kaggle can verify that they are the same.

    python tools/s2_00_m5_manifest.py           # unpack (if needed) and write the manifest
    python tools/s2_00_m5_manifest.py --check   # verify the local files against it
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "m5"
ZIP = RAW / "m5-forecasting-accuracy.zip"
MANIFEST = ROOT / "data" / "manifests" / "m5.sha256"
FILES = ["calendar.csv", "sales_train_evaluation.csv", "sales_train_validation.csv",
         "sample_submission.csv", "sell_prices.csv"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not args.check:
        with zipfile.ZipFile(ZIP) as z:
            for name in FILES:
                if not (RAW / name).exists():
                    z.extract(name, RAW)
        md5 = hashlib.md5(ZIP.read_bytes()).hexdigest()
        lines = [f"{sha256(ZIP)}  {ZIP.name}"] + [f"{sha256(RAW / n)}  {n}" for n in FILES]
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {MANIFEST.relative_to(ROOT)}; zip MD5 {md5}")
        return 0
    bad = 0
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        ok = (RAW / name).exists() and sha256(RAW / name) == h
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {name}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
