"""Summary of the pre-specified sensitivity analyses (pre-registration section 10).

Aggregates the per-first-stage rows of the confirmatory tables `tab_rules.csv` (rules and
sensitivity variants, primary split) and `tab_seeds.csv` (stage-two seeds 1 to 4) over
the four first stages, per dataset. Pure aggregation of registered outputs: no model is
fitted and no statistic is re-estimated (decision D32).

    python tools/s4_00_sensitivity_summary.py

Writes results/stage4/sensitivity_rules.csv and results/stage4/sensitivity_seeds.csv.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "stage3" / "confirm" / "analysis"
OUT = ROOT / "results" / "stage4"

AGG = dict(n_units=("n", "sum"), n_correction_used=("n_correction_used", "sum"),
           mean_chg_vs_s1_pct=("mean_chg_vs_s1_pct", "mean"),
           n_worse_than_s1=("n_worse_than_s1", "sum"),
           worst_chg_vs_s1_pct=("worst_chg_vs_s1_pct", "max"),
           mean_regret_pct=("mean_regret_pct", "mean"),
           max_regret_pct=("max_regret_pct", "max"),
           decision_accuracy=("decision_accuracy", "mean"))


def summarise(df: pd.DataFrame, keys) -> pd.DataFrame:
    order = {r: i for i, r in enumerate(df["rule"].unique())}
    g = df.groupby(keys, sort=False).agg(**AGG).reset_index()
    g["share_used_pct"] = 100 * g["n_correction_used"] / g["n_units"]
    g["_o"] = g["rule"].map(order)
    return g.sort_values(["dataset", "_o"] + [k for k in keys if k not in ("dataset", "rule")]).drop(columns="_o")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rules = pd.read_csv(SRC / "tab_rules.csv")
    seeds = pd.read_csv(SRC / "tab_seeds.csv")
    summarise(rules, ["dataset", "rule"]).to_csv(OUT / "sensitivity_rules.csv", index=False)
    summarise(seeds, ["dataset", "rule", "seed"]).to_csv(OUT / "sensitivity_seeds.csv", index=False)
    print(f"written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
