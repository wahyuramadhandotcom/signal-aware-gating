"""Stage 1d: protection-opportunity frontier of the lower-bound gating rule.

For the lower-bound rule (correction used only when a lower percentile q of the
bootstrap distribution of R2res is > 0 and validation holds at least MIN_BLOCKS time
blocks), this script varies q and reports, on every development set,
  * protection: how many configurations end up worse than stage one, and the worst case;
  * opportunity: how many beneficial corrections are switched off.
q = 50 is the point rule (median of the bootstrap distribution). Both the centred and the
uncentred R2res are shown. Reads s1b_units.csv and s1c_units.csv; trains nothing.

Output: results/stage1/s1d_frontier.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag.paths import RESULTS  # noqa: E402

STAGE = RESULTS / "stage1"
MIN_BLOCKS = 10
QS = (5, 10, 15, 20, 25, 50)


def sets():
    b = pd.read_csv(STAGE / "s1b_units.csv")
    c = pd.read_csv(STAGE / "s1c_units.csv")
    yield "PharmaSales primary (20 distinct)", b[(b.dataset == "PharmaSales") & ~b.duplicate], ""
    yield "PharmaSales 4 origins (128)", c[c.dataset == "PharmaSales"], ""
    yield "Rossmann primary (9)", b[b.dataset == "Rossmann"], "_orig"
    yield "Rossmann 4 origins (4)", c[c.dataset == "Rossmann"], "_orig"


def main():
    out = []
    for label, d, x in sets():
        gain = d[f"test_gain_pct{x}"]                      # improvement at w* over stage one
        for kind, col in (("uncentred", "R2res_uncentred"), ("centred", "R2res")):
            for q in QS:
                stat = d[f"{col}_lb5"] if q == 5 else d[f"{col}_p{q}"]
                use = (stat > 0) & (d.n_blocks >= MIN_BLOCKS) & (d.w_star > 0)
                # change vs stage one: -gain when the correction is used, 0 otherwise
                chg = np.where(use, -gain, 0.0)
                out.append({"set": label, "statistic": kind, "percentile": q, "n": len(d),
                            "n_used": int(use.sum()),
                            "n_worse_than_s1": int((chg > 1e-12).sum()), "worst_chg_vs_s1_pct": float(chg.max()),
                            "n_beneficial_switched_off": int(((~use) & (gain > 0)).sum()),
                            "mean_chg_vs_s1_pct": float(chg.mean())})
    df = pd.DataFrame(out)
    df.to_csv(STAGE / "s1d_frontier.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[df.statistic == "uncentred"].round(3).to_string(index=False))
    print()
    print(df[df.statistic == "centred"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
