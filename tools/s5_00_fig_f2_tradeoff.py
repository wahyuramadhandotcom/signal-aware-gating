"""Figure F2: the protection-opportunity trade-off of the gating rules (confirmation data).

Reads results/stage4/sensitivity_rules.csv (made by tools/s4_00_sensitivity_summary.py
from the registered confirmatory tables; primary split, four first stages pooled) and
draws one panel per dataset: x = share of units whose test RMSE is worse than the first
stage alone (S1), y = mean RMSE reduction against S1 (mean over first stages). Up and to
the left is better. Fits nothing (decision D34; figure drafted for agreement before use in the manuscript).

    python tools/s5_00_fig_f2_tradeoff.py

Writes results/figures/f2_protection_opportunity.pdf and .png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "stage4" / "sensitivity_rules.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "figures"

# three groups; colours from a palette validated for colour-vision deficiency
# (all pairs), shapes as secondary encoding for greyscale print
GROUPS = {
    "main": dict(label="Registered main rule and its pre-specified variants",
                 color="#257de0", marker="o"),
    "validation": dict(label="Validation-only gates (no signal test)",
                       color="#f47230", marker="s"),
    "signal": dict(label="Other signal-based gates",
                   color="#00b894", marker="^"),
}
RULE_GROUP = {
    "sa_main": "main", "sens_p5": "main", "sens_p20": "main", "sens_b8": "main",
    "sens_b12": "main", "sens_blk14": "main", "sens_boot1000": "main",
    "sens_boot5000": "main", "sens_centred": "main",
    "scalar": "validation", "panel_scalar": "validation", "ungated": "validation",
    "binary": "validation",
    "sa_point": "signal", "sa_lb": "signal", "sa_grid": "signal", "sa_uncent": "signal",
    "sa_unc_lb": "signal", "soft": "signal",
}
# direct labels with leader lines: only the rules the text discusses; text positions in
# data coordinates per dataset (the pre-specified variants are named in the caption)
LABELS = {"sa_main": "Main rule (registered)", "scalar": "Scalar, per series",
          "panel_scalar": "Scalar, panel (published AR-LRX)", "ungated": "Ungated",
          "soft": "Soft gate", "sens_centred": "Centred R\u00b2 variant"}
TEXT_AT = {
    "m5": {"sa_main": (0.75, 29.0), "scalar": (1.05, 35.0), "panel_scalar": (1.75, 31.1),
           "soft": (0.05, 35.4), "sens_centred": (0.75, 23.3)},
    "favorita": {"sa_main": (7.2, 12.0), "scalar": (8.6, 14.6), "panel_scalar": (10.2, 12.95),
                 "ungated": (13.0, 10.0), "soft": (1.0, 14.6), "sens_centred": (4.5, 8.0)},
}
SAME_POINT = {"m5": {"panel_scalar": "Ungated = scalar, panel\n(published AR-LRX)"}}
TITLES = {"m5": "(a) M5, 280 units", "favorita": "(b) Favorita, 4,748 units"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> int:
    df = pd.read_csv(SRC)
    df["pct_worse"] = 100 * df["n_worse_than_s1"] / df["n_units"]
    df["gain"] = -df["mean_chg_vs_s1_pct"]
    df["group"] = df["rule"].map(RULE_GROUP)
    if df["group"].isna().any():
        raise SystemExit(f"unmapped rules: {df.loc[df['group'].isna(), 'rule'].tolist()}")

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "mathtext.default": "regular",
                         "pdf.fonttype": 42, "font.size": 8.5,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, ds in zip(axes, ["m5", "favorita"]):
        d = df[df["dataset"] == ds]
        for g, st in GROUPS.items():
            x = d[d["group"] == g]
            size = [70 if r == "sa_main" else 34 for r in x["rule"]]
            ax.scatter(x["pct_worse"], x["gain"], s=size, color=st["color"], marker=st["marker"],
                       edgecolor="white", linewidth=1.2, zorder=3, label=st["label"])
        for _, r in d.iterrows():
            if r["rule"] in TEXT_AT[ds]:
                text = SAME_POINT.get(ds, {}).get(r["rule"], LABELS[r["rule"]])
                ax.annotate(text, (r["pct_worse"], r["gain"]), xytext=TEXT_AT[ds][r["rule"]],
                            textcoords="data", fontsize=7, color=INK, va="center",
                            arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.5,
                                            shrinkA=1, shrinkB=4), zorder=4)
        ax.set_title(TITLES[ds], fontsize=8.5, color=INK, loc="left")
        ax.set_xlabel(r"Units worse than $S_1$ on the test block (%)")
        ax.grid(True, color=GRID, linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        xmax = d["pct_worse"].max()
        ax.set_xlim(-0.05 * xmax, 1.35 * xmax)
        ylo, yhi = d["gain"].min(), d["gain"].max()
        pad = 0.08 * (yhi - ylo)
        ax.set_ylim(ylo - pad, yhi + 2.6 * pad)
    axes[0].set_ylabel(r"Mean RMSE reduction against $S_1$ (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.2,
               bbox_to_anchor=(0.5, -0.01), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"f2_protection_opportunity.{ext}", dpi=300, bbox_inches="tight")
    print(f"written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
