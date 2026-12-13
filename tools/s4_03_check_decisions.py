"""Re-derive every registered hypothesis decision from the confirmatory table (decision D37).

Reads results/stage3/confirm/analysis/tab_hypotheses.csv and applies the decision rules of
the registration (prereg section 9) independently of src/sag/inference.py:
H1 5th percentile of rho_on > 0 and 95% interval of rho_on - rho_off above 0; H2 one-sided
p < 0.05; H3 upper limit of the 90% interval < 0.5% and share of units with loss > 2%
below 10%; H6a upper limit of the 90% interval <= 0.5%; H4, H5, H5b, H6b, H7 Benjamini-
Hochberg q < 0.05 over the secondary family (q recomputed here from the p-values);
H2 and H3 overall by intersection-union. Fits nothing.

    python tools/s4_03_check_decisions.py

Writes results/stage4/check_decisions.csv and exits 1 on any disagreement.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "stage3" / "confirm" / "analysis" / "tab_hypotheses.csv"
OUT = ROOT / "results" / "stage4" / "check_decisions.csv"
FAMILY = ["H4", "H5", "H5b", "H6b", "H7"]


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def main() -> int:
    h = pd.read_csv(TAB)
    per = h[h.dataset != "all"].copy()
    fam = per.hypothesis.isin(FAMILY) & per.p.notna()
    per["q_check"] = np.nan
    per.loc[fam, "q_check"] = bh(per.loc[fam, "p"].to_numpy(float))

    def decide(r):
        if r.hypothesis == "H1":
            p5 = float(re.search(r"5th pct ([\-0-9.eE]+)", r.note).group(1))
            return p5 > 0 and r.ci_lo > 0
        if r.hypothesis == "H2":
            return r.p < 0.05
        if r.hypothesis == "H3":
            share = float(re.search(r"> [0-9.]+%: ([0-9.eE\-]+)", r.note).group(1))
            return r.ci_hi < 0.5 and share < 0.10
        if r.hypothesis == "H6a":
            return r.ci_hi <= 0.5
        return r.q_check < 0.05

    per["supported_check"] = per.apply(decide, axis=1)
    per["supported_table"] = per.supported.astype(str) == "True"
    rows = per[["dataset", "hypothesis", "p", "q_bh", "q_check", "supported_table", "supported_check"]].copy()
    for hyp in ("H2", "H3"):
        s = per[per.hypothesis == hyp]
        tab = h[(h.dataset == "all") & (h.hypothesis == hyp)].supported.astype(str).iloc[0] == "True"
        rows.loc[len(rows)] = ["all", hyp, np.nan, np.nan, np.nan, tab, bool(s.supported_check.all())]
    rows["agree"] = rows.supported_table == rows.supported_check
    qdiff = float(np.nanmax(np.abs(per.q_bh - per.q_check)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT, index=False)
    print(rows.to_string(index=False))
    print(f"\nmax |q_bh - q_check| = {qdiff:.3g}; decisions agreeing: {int(rows.agree.sum())}/{len(rows)}")
    return 0 if rows.agree.all() and qdiff < 1e-12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
