"""Compare two stores of confirmatory jobs, e.g. an independent re-run by a co-author.

Every job present in both stores is loaded and compared field by field: arrays must be
bit-identical (np.array_equal, NaN equal to NaN), data frames identical (DataFrame.equals),
scalars and strings equal. Fields that describe the run rather than its result (runtime,
git state, environment) are reported but not required to match. Fits nothing (decision D36).

    python tools/s4_02_compare_runs.py --a results/stage3/confirm --b <other store> [--dataset m5]

Writes <b>/compare_with_a.json and prints a summary. Tree-based models are bit-identical
only on the same operating system (external/arlrx/REPRODUCE.md, section 7).
"""
import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

RUN_FIELDS = {"runtime_min", "git", "environment"}


def diff(a, b, path=""):
    """Return a list of paths at which a and b differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            if path == "" and k in RUN_FIELDS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k} (missing in {'a' if k not in a else 'b'})")
            else:
                out += diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a2, b2 = np.asarray(a), np.asarray(b)
        same = a2.shape == b2.shape and (np.array_equal(a2, b2, equal_nan=a2.dtype.kind == "f")
                                         if a2.dtype.kind in "fc" else np.array_equal(a2, b2))
        return [] if same else [path]
    if isinstance(a, pd.DataFrame) or isinstance(b, pd.DataFrame):
        same = isinstance(a, pd.DataFrame) and isinstance(b, pd.DataFrame) and a.equals(b)
        return [] if same else [path]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [path]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}[{i}]")
        return out
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return []
    return [] if a == b else [path]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="reference store (contains jobs/)")
    ap.add_argument("--b", required=True, help="store to compare (contains jobs/)")
    ap.add_argument("--dataset", default=None, help="restrict to one dataset, e.g. m5")
    args = ap.parse_args()
    ja, jb = Path(args.a) / "jobs", Path(args.b) / "jobs"
    pat = f"{args.dataset}/**/*.pkl" if args.dataset else "**/*.pkl"
    files_a = {p.relative_to(ja).as_posix() for p in ja.glob(pat)}
    files_b = {p.relative_to(jb).as_posix() for p in jb.glob(pat)}
    common = sorted(files_a & files_b)
    report = {"a": str(Path(args.a).resolve()), "b": str(Path(args.b).resolve()),
              "only_in_a": sorted(files_a - files_b), "only_in_b": sorted(files_b - files_a),
              "jobs": {}}
    for rel in common:
        with open(ja / rel, "rb") as fa, open(jb / rel, "rb") as fb:
            A, B = pickle.load(fa), pickle.load(fb)
        d = diff(A, B)
        report["jobs"][rel] = {"identical": not d, "differences": d[:20],
                               "env_a": A.get("environment"), "env_b": B.get("environment"),
                               "commit_a": (A.get("git") or {}).get("commit"),
                               "commit_b": (B.get("git") or {}).get("commit")}
    n_same = sum(v["identical"] for v in report["jobs"].values())
    report["summary"] = {"compared": len(common), "identical": n_same,
                         "different": len(common) - n_same,
                         "only_in_a": len(report["only_in_a"]), "only_in_b": len(report["only_in_b"])}
    out = Path(args.b) / "compare_with_a.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))
    for rel, v in report["jobs"].items():
        if not v["identical"]:
            print(f"DIFFERENT {rel}: {v['differences'][:5]}")
    print(f"report: {out}")
    return 0 if n_same == len(common) and common else 1


if __name__ == "__main__":
    raise SystemExit(main())
