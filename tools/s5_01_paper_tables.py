"""Build the LaTeX tables and in-text number macros of the paper from the result files.

Every number in the paper that comes from the confirmatory study is written by this script
from the files of this repository; nothing is typed by hand (decision D39).

    python tools/s5_01_paper_tables.py [<repository root>] [<output folder>]

Defaults: repository root = the parent of tools/, output = results/paper_tables/.
Reads   results/stage3/confirm/analysis/tab_hypotheses.csv, tab_accuracy.csv,
        tab_multiorigin.csv, tab_panel_level.csv, results/stage3/confirm/run_log.csv,
        results/stage4/sensitivity_rules.csv, sensitivity_seeds.csv, ets_favorita_*.
Writes  t4_hypotheses.tex (Table 4), t5_tradeoff.tex (Table 5), t6_seeds.tex (Table 6),
        t7_accuracy.tex (Table 7), s1_accuracy_all.tex, s2_multiorigin.tex,
        s3_panel_level.tex (supplementary Tables S1 to S3) and numbers.tex (one
        \\newcommand per number used in the text). Fits nothing.
"""
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "results" / "paper_tables"
A = REPO / "results" / "stage3" / "confirm" / "analysis"
S4 = REPO / "results" / "stage4"
DS = {"m5": "M5", "favorita": "Favorita"}
FS = {"linear": "Linear", "structural": "Structural", "struct_linear": "Structural-linear", "ets": "ETS"}
MACROS: dict = {}


def num(x, d=1, sign=False):
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s.replace("-", "$-$").replace("+", "$+$") if sign else s.replace("-", "$-$")


def pval(p):
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def macro(name, value):
    if name in MACROS:
        raise SystemExit(f"duplicate macro {name}")
    MACROS[name] = value


def ds_key(ds):
    return "M" if ds == "m5" else "F"


# ---------------------------------------------------------------- hypotheses (Table 4)
HK = {"H1": "HOne", "H2": "HTwo", "H3": "HThree", "H4": "HFour", "H5": "HFive", "H5b": "HFiveb",
      "H6a": "HSixa", "H6b": "HSixb", "H7": "HSeven"}


def hypotheses():
    h = pd.read_csv(A / "tab_hypotheses.csv")
    rows = []
    label = {"H1": r"H1: $\rho_{\mathrm{on}}-\rho_{\mathrm{off}}$", "H2": r"H2: $d$ (\% of RMSE$_{S_1}$)",
             "H3": r"H3: mean loss (\%)", "H4": r"H4: $\Delta$ SD of $w$", "H5": r"H5: $\Delta$ regret (pp)",
             "H5b": r"H5b: $\Delta$ regret (pp)", "H6a": r"H6a: change vs ETS (\%)",
             "H6b": r"H6b: share improved", "H7": r"H7: $\Delta$ correctness"}
    order = ["H1", "H2", "H3", "H4", "H5", "H5b", "H6a", "H6b", "H7"]
    for hid in order:
        for ds in ["m5", "favorita"]:
            r = h[(h.dataset == ds) & (h.hypothesis == hid)]
            if r.empty:
                continue
            r = r.iloc[0]
            # at most three significant digits where possible (IJF Guide for Authors, Tables)
            cd = 1 if hid in ("H2", "H3", "H6a") else 2
            ci = "--" if pd.isna(r.ci_lo) else f"[{num(r.ci_lo, cd)}, {num(r.ci_hi, cd)}]"
            est = num(r.estimate, 3 if hid in ("H1", "H4", "H6b", "H7", "H5", "H5b") else 1)
            q = "--" if pd.isna(r.q_bh) else pval(r.q_bh)
            sup = "yes" if str(r.supported) == "True" else "no"
            rows.append(f"{label[hid]} & {DS[ds]} & {int(r.n_series):,} & {int(r.n_units):,} & {est} & {ci} & "
                        f"{pval(r.p)} & {q} & {sup} \\\\")
            k = HK[hid] + ds_key(ds)
            macro(f"{k}est", est)
            if not pd.isna(r.ci_lo):
                macro(f"{k}lo", num(r.ci_lo, cd))
                macro(f"{k}hi", num(r.ci_hi, cd))
        if hid in ("H2", "H3", "H7", "H1"):
            rows.append(r"\addlinespace")
    for hid in ("H2", "H3"):
        r = h[(h.dataset == "all") & (h.hypothesis == hid)].iloc[0]
        rows.append(f"{hid}: both datasets (intersection-union) & both & & & & & & & "
                    f"{'yes' if str(r.supported) == 'True' else 'no'} \\\\")
    body = "\n".join(rows)
    (OUT / "t4_hypotheses.tex").write_text(
        "\\begin{table}[t]\n\\centering\\footnotesize\n"
        "\\caption{Confirmatory tests of the registered hypotheses (primary split for H1--H3, H6, H7; rolling "
        "origins for H4; earthquake origins for H5). Estimates are on the scale given in the first column; "
        "intervals are cluster-bootstrap intervals over series (95\\% for H1, 90\\% for H3 and H6a); "
        "$q$ is the Benjamini--Hochberg value within the family of secondary hypotheses with a $p$-value. "
        "H2 and H3 are primary. Estimates are means over series of per-series values; Series and Units count the series and units that qualify for the "
        "test. The rank and sign tests (H2, H4, H5, H5b, H6b, H7) work on ranks or signs, so their direction "
        "can differ from that of the mean (H5, Section~\\ref{sec:origins}).}\n\\label{tab:hypotheses}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}llrrrlllc@{}}\n\\toprule\n"
        "Hypothesis and statistic & Dataset & Series & Units & Estimate & Interval & $p$ & $q$ & Supported \\\\\n"
        "\\midrule\n" + body + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n", encoding="utf-8")
    # details used in the text
    for ds in ["m5", "favorita"]:
        k = ds_key(ds)
        sub = h[h.dataset == ds].set_index("hypothesis")
        note = sub.loc["H2", "note"]
        macro(f"HTwoMed{k}", num(float(note.split("median ")[1].split(";")[0]), 1))
        macro(f"HTwoUnits{k}", f"{int(sub.loc['H2', 'n_units']):,}")
        macro(f"HTwoSeries{k}", f"{int(sub.loc['H2', 'n_series']):,}")
        share = float(sub.loc["H3", "note"].split(": ")[1].split(";")[0])
        macro(f"HThreeShare{k}", num(100 * share, 1))
        macro(f"HThreeUnits{k}", f"{int(sub.loc['H3', 'n_units']):,}")
        n1 = sub.loc["H1", "note"]
        macro(f"RhoOn{k}", num(float(n1.split("rho_on ")[1].split(" ")[0]), 2))
        macro(f"RhoOff{k}", num(float(n1.split("rho_off ")[1].split(";")[0]), 2))
        n6 = sub.loc["H6b", "note"]
        macro(f"SixbImp{k}", n6.split("improved ")[1].split(" of")[0])
        macro(f"SixbN{k}", n6.split(" of ")[1].split(" ")[0])
    nf = h[(h.dataset == "favorita") & (h.hypothesis == "H5")].iloc[0].note
    macro("HFiveMedF", num(float(nf.split("median ")[1]), 2))


# ------------------------------------------------------- protection-opportunity (Table 5)
RULES = [("scalar", "Scalar gate, per series ($w^*_i$)"), ("panel_scalar", "Scalar gate, panel (published AR-LRX)"),
         ("ungated", "Ungated ($w=1$)"), ("binary", r"Binary ($w\in\{0,1\}$)"),
         ("sa_main", r"\textbf{Main rule (registered)}"), ("sens_p5", r"\quad 5th instead of 10th percentile"),
         ("sens_p20", r"\quad 20th instead of 10th percentile"), ("sens_b8", r"\quad at least 8 blocks"),
         ("sens_b12", r"\quad at least 12 blocks"), ("sens_blk14", r"\quad 14-day bootstrap blocks"),
         ("sens_centred", r"\quad centred $R^2$"), ("sens_boot1000", r"\quad 1,000 replicates"),
         ("sens_boot5000", r"\quad 5,000 replicates"), ("sa_point", r"Centred $R^2>0$ (point)"),
         ("sa_lb", r"Centred $R^2$, lower bound"), ("sa_grid", r"Centred $R^2$, grid median"),
         ("sa_uncent", r"Uncentred $R^2_u>0$ (point)"), ("sa_unc_lb", r"Uncentred $R^2_u$, 5th percentile"),
         ("soft", "Soft gate")]


def tradeoff():
    s = pd.read_csv(S4 / "sensitivity_rules.csv").set_index(["dataset", "rule"])
    rows = []
    for rule, lab in RULES:
        cells = []
        for ds in ["m5", "favorita"]:
            r = s.loc[(ds, rule)]
            cells += [f"{100 * r.n_correction_used / r.n_units:.0f}", f"{int(r.n_worse_than_s1):,}",
                      num(r.worst_chg_vs_s1_pct, 0), num(-r.mean_chg_vs_s1_pct, 1), num(r.mean_regret_pct, 1),
                      "--" if pd.isna(r.decision_accuracy) else f"{r.decision_accuracy:.2f}"]
        rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
        if rule in ("binary", "sens_boot5000"):
            rows.append(r"\addlinespace")
    n = {ds: int(s.loc[(ds, "scalar")].n_units) for ds in ["m5", "favorita"]}
    (OUT / "t5_tradeoff.tex").write_text(
        "\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{Protection and opportunity of the gating rules on the primary split, pooled over the four "
        f"first stages (M5: {n['m5']} units; Favorita: {n['favorita']:,} units). Used: share of units in which "
        "the correction is used (\\%); Worse: units with a test RMSE above $S_1$ alone; Worst: largest RMSE "
        "increase against $S_1$ (\\%); Gain: mean RMSE reduction against $S_1$ (\\%, mean over first stages); "
        "Regret: mean excess RMSE over the best $w$ on the test grid (\\%); Correct: share of correct on/off "
        "decisions. Indented rows are the pre-specified sensitivity variants of the main rule.}\n"
        "\\label{tab:tradeoff}\n\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}lrrrrrrrrrrrr@{}}\n\\toprule\n"
        " & \\multicolumn{6}{c}{M5} & \\multicolumn{6}{c}{Favorita} \\\\\n"
        "\\cmidrule(lr){2-7}\\cmidrule(l){8-13}\n"
        "Rule & Used & Worse & Worst & Gain & Regret & Correct & Used & Worse & Worst & Gain & Regret & Correct \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n", encoding="utf-8")
    for ds in ["m5", "favorita"]:
        k = ds_key(ds)
        for rule, nm in [("sa_main", "Main"), ("scalar", "Scalar"), ("panel_scalar", "Panel"),
                         ("ungated", "Ungated"), ("soft", "Soft"), ("sens_p5", "Pfive"), ("sens_p20", "Ptwenty"),
                         ("sens_centred", "Centred")]:
            r = s.loc[(ds, rule)]
            macro(f"Worse{nm}{k}", f"{int(r.n_worse_than_s1):,}")
            macro(f"Gain{nm}{k}", num(-r.mean_chg_vs_s1_pct, 1))
            macro(f"Worst{nm}{k}", num(r.worst_chg_vs_s1_pct, 0))
            macro(f"Used{nm}{k}", f"{100 * r.n_correction_used / r.n_units:.0f}")
            if not pd.isna(r.decision_accuracy):
                macro(f"Correct{nm}{k}", f"{r.decision_accuracy:.2f}")
        macro(f"Units{k}", f"{n[ds]:,}")


# ------------------------------------------------------------------ seeds (Table 6)
def seeds():
    s = pd.read_csv(S4 / "sensitivity_seeds.csv")
    rows = []
    for ds in ["m5", "favorita"]:
        for seed in [42, 1, 2, 3, 4]:
            cells = []
            for rule in ["sa_main", "scalar", "panel_scalar"]:
                r = s[(s.dataset == ds) & (s.seed == seed) & (s.rule == rule)].iloc[0]
                cells += [f"{int(r.n_correction_used):,}", f"{int(r.n_worse_than_s1):,}", num(-r.mean_chg_vs_s1_pct, 1)]
            lab = f"{DS[ds]} & {seed}{' (registered)' if seed == 42 else ''}"
            rows.append(lab + " & " + " & ".join(cells) + r" \\")
        rows.append(r"\addlinespace")
        m = s[(s.dataset == ds) & (s.rule == "sa_main")]
        k = ds_key(ds)
        macro(f"SeedUsedMin{k}", f"{int(m.n_correction_used.min()):,}")
        macro(f"SeedUsedMax{k}", f"{int(m.n_correction_used.max()):,}")
    (OUT / "t6_seeds.tex").write_text(
        "\\begin{table}[t]\n\\centering\\footnotesize\n"
        "\\caption{Stage-two seed (pre-specified sensitivity analysis, primary split, four first stages pooled): "
        "units in which the correction is used (Used), units worse than $S_1$ (Worse) and mean RMSE reduction "
        "against $S_1$ (Gain, \\%).}\n\\label{tab:seeds}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}llrrrrrrrrr@{}}\n\\toprule\n"
        " & & \\multicolumn{3}{c}{Main rule} & \\multicolumn{3}{c}{Scalar, per series} & "
        "\\multicolumn{3}{c}{Scalar, panel} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(l){9-11}\n"
        "Dataset & Seed & Used & Worse & Gain & Used & Worse & Gain & Used & Worse & Gain \\\\\n\\midrule\n"
        + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n", encoding="utf-8")


# ---------------------------------------------------------------- accuracy (Table 7)
CMP = [("S1[{fs}]", "$S_1$ alone"), ("scalar[{fs}]", "Scalar gate, per series"),
       ("panel_scalar[{fs}]", "Scalar gate, panel (published AR-LRX)"), ("S1[ets]", "ETS alone"),
       ("xgboost", "XGBoost (global)"), ("lightgbm", "LightGBM (global)"),
       ("aug_structural", "AR-LRX-Aug, structural"), ("aug_struct_linear", "AR-LRX-Aug, structural-linear"),
       ("seasonal_naive", "Seasonal naive")]


def accuracy():
    a = pd.read_csv(A / "tab_accuracy.csv")
    rows = []
    for fs in ["linear", "ets"]:
        rows.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{Main rule with the {FS[fs].lower()} first stage}}}} \\\\")
        for pat, lab in CMP:
            b = pat.format(fs=fs)
            if fs == "ets" and b == "S1[ets]" and pat == "S1[ets]":
                continue
            cells = []
            for ds in ["m5", "favorita"]:
                r = a[(a.dataset == ds) & (a.first_stage == fs) & (a.model_b == b)]
                if r.empty:
                    raise SystemExit(f"missing comparison {ds} {fs} {b}")
                r = r.iloc[0]
                cells += [num(r.rel_diff_pct, 1, sign=True),
                          f"[{num(r.twoway_ci_lo_pct, 1)}, {num(r.twoway_ci_hi_pct, 1)}]",
                          f"{r.geo_mean_series_rmse_ratio:.3f}", f"{r.dm_n_series_favour_a}/{r.dm_n_series_favour_b}"]
                if fs == "linear":
                    k = ds_key(ds)
                    nm = {"S1[linear]": "Sone", "scalar[linear]": "Scalar", "panel_scalar[linear]": "Panel",
                          "S1[ets]": "Ets", "xgboost": "Xgb", "lightgbm": "Lgbm", "aug_structural": "AugS",
                          "aug_struct_linear": "AugSL", "seasonal_naive": "Snaive"}[b]
                    macro(f"Acc{nm}{k}", num(r.rel_diff_pct, 1, sign=True))
                    macro(f"Acc{nm}{k}lo", num(r.twoway_ci_lo_pct, 1))
                    macro(f"Acc{nm}{k}hi", num(r.twoway_ci_hi_pct, 1))
            rows.append(f"\\quad vs {lab} & " + " & ".join(cells) + r" \\")
        rows.append(r"\addlinespace")
    for ds in ["m5", "favorita"]:
        r = a[(a.dataset == ds) & (a.first_stage == "linear") & (a.model_b == "xgboost")].iloc[0]
        macro(f"RmsseMain{ds_key(ds)}", f"{r.mean_rmsse_a:.3f}")
        macro(f"RmsseXgb{ds_key(ds)}", f"{r.mean_rmsse_b:.3f}")
        r = a[(a.dataset == ds) & (a.first_stage == "linear") & (a.model_b == "lightgbm")].iloc[0]
        macro(f"RmsseLgbm{ds_key(ds)}", f"{r.mean_rmsse_b:.3f}")
    (OUT / "t7_accuracy.tex").write_text(
        "\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
        "\\caption{Test accuracy of the main rule against the comparators (primary split, original scale). "
        "$\\Delta$: relative difference of the panel RMSE (\\%; negative favours the main rule) with the 95\\% "
        "two-way bootstrap interval over series and 7-day date blocks; GM: geometric mean of the per-series "
        "RMSE ratios; DM: number of series in which the Diebold--Mariano test with the HLN correction favours "
        "the main rule / the comparator at the 5\\% level. The other first stages are reported in the "
        "supplementary material.}\n\\label{tab:accuracy}\n"
        "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}{@{}lrlrrrlrr@{}}\n\\toprule\n"
        " & \\multicolumn{4}{c}{M5 (70 series)} & \\multicolumn{4}{c}{Favorita (1,187 series)} \\\\\n"
        "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\n"
        "Comparison & $\\Delta$ & Interval & GM & DM & $\\Delta$ & Interval & GM & DM \\\\\n\\midrule\n"
        + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n", encoding="utf-8")


# ------------------------------------------------------------------ run record
def runs():
    log = pd.read_csv(REPO / "results" / "stage3" / "confirm" / "run_log.csv")
    log["ds"] = log.job.str.split("/").str[0]
    macro("NJobs", f"{len(log)}")
    macro("NJobsM", f"{(log.ds == 'm5').sum()}")
    macro("NJobsF", f"{(log.ds == 'favorita').sum()}")
    macro("NJobsOk", f"{(log.status == 'ok').sum()}")
    macro("RunHours", num(log.runtime_min.sum() / 60, 1))
    macro("RunCommit", log.commit.iloc[0][:7])
    if log.commit.nunique() != 1 or log.dirty.any():
        raise SystemExit("run log is not from one clean commit")


# ------------------------------------------------------------- exploratory (Section 6)
def exploratory():
    import json
    e = json.loads((S4 / "ets_favorita_summary.json").read_text(encoding="utf-8"))
    macro("EtsRmse", num(e["rmse_original"], 1))
    for k, nm in [("1", "One"), ("3", "Three"), ("5", "Five")]:
        macro(f"EtsShare{nm}", num(100 * e["share_top"][k], 0))
    macro("EtsRmseNoThree", num(e["rmse_without_top"]["3"], 0))
    macro("EtsBigN", str(e["n_obs_abs_err_gt_50000"]))
    d = pd.read_csv(S4 / "ets_favorita_dates.csv").set_index("date")
    for day, nm in [("2016-12-25", "Xmas"), ("2017-01-01", "Ny")]:
        macro(f"EtsZero{nm}", f"{int(d.loc[day, 'n_y_zero']):,}")
        macro(f"EtsLogErr{nm}", f"{int(d.loc[day, 'n_log_err_gt2']):,}")
    damped = [v for k, v in e["spec_counts_all"].items() if '"damped": true' in k and '"seasonal": "add"' in k]
    macro("EtsDampedSeasonal", f"{damped[0]:,}")
    a = pd.read_csv(A / "tab_accuracy.csv")
    for ds in ["m5", "favorita"]:
        for fs, nm in [("structural", "Struct"), ("struct_linear", "StructLin")]:
            r = a[(a.dataset == ds) & (a.first_stage == fs) & (a.model_b == "xgboost")].iloc[0]
            macro(f"Acc{nm}Xgb{ds_key(ds)}", num(r.rel_diff_pct, 1, sign=True))
        lin = a[(a.dataset == ds) & (a.first_stage == "linear")].set_index("model_b")
        macro(f"RmseEtsAlone{ds_key(ds)}", num(lin.loc["S1[ets]", "rmse_b"], 1))
        macro(f"RmseSnaive{ds_key(ds)}", num(lin.loc["seasonal_naive", "rmse_b"], 1))


# ------------------------------------------------------------ supplementary material
def supplementary():
    a = pd.read_csv(A / "tab_accuracy.csv")
    blocks = []
    for ds in ["m5", "favorita"]:
        rows = []
        for fs in ["linear", "structural", "struct_linear", "ets"]:
            rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{Main rule with the {FS[fs].lower()} first stage}}}} \\\\")
            for _, r in a[(a.dataset == ds) & (a.first_stage == fs)].iterrows():
                lab = r.comparison.split(" vs ")[1].replace("_", "\\_")
                rows.append(f"\\quad vs {lab} & {num(r.rmse_a, 1)} & {num(r.rmse_b, 1)} & {num(r.rel_diff_pct, 1, sign=True)} & "
                            f"[{num(r.twoway_ci_lo_pct, 1)}, {num(r.twoway_ci_hi_pct, 1)}] & {r.geo_mean_series_rmse_ratio:.3f} & "
                            f"{r.mean_rmsse_a:.3f}/{r.mean_rmsse_b:.3f} & {r.dm_n_series_favour_a}/{r.dm_n_series_favour_b} \\\\")
        blocks.append(
            "\\begin{table}[p]\n\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
            f"\\caption{{Test accuracy of the main rule against all comparators, {DS[ds]}, primary split, original scale. "
            "RMSE: panel RMSE of the main rule and of the comparator; $\\Delta$ and interval as in Table 7 of the paper; "
            "GM: geometric mean of per-series RMSE ratios; RMSSE: mean RMSSE of main rule / comparator; DM: series favouring "
            "main rule / comparator (5\\% level).}\n"
            f"\\label{{tab:S-acc-{ds}}}\n\\resizebox{{\\textwidth}}{{!}}{{%\n"
            "\\begin{tabular}{@{}lrrrlrrr@{}}\n\\toprule\n"
            "Comparison & RMSE main & RMSE comp. & $\\Delta$ (\\%) & Interval & GM & RMSSE & DM \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
    (OUT / "s1_accuracy_all.tex").write_text("\n".join(blocks), encoding="utf-8")

    m = pd.read_csv(A / "tab_multiorigin.csv")
    m = m[m.scope == "all origins"]
    rows = []
    gates = ["single", "mo_val_mean", "mo_val_worst", "mo_bt_mean", "main", "main_mo"]
    for (ds, fam), g0 in m.groupby(["dataset", "family"], sort=False):
        rows.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{DS[ds]}, {fam} origins}}}} \\\\")
        for fs in ["linear", "structural", "struct_linear", "ets"]:
            for gate in gates:
                r = g0[(g0.first_stage == fs) & (g0.gate == gate)]
                if r.empty:
                    continue
                r = r.iloc[0]
                gname = gate.replace("_", "\\_")
                rows.append(f"\\quad {FS[fs]} & {gname} & {int(r.n):,} & {int(r.n_worse_than_s1):,} & "
                            f"{num(-r.mean_chg_vs_s1_pct, 1)} & {num(r.mean_regret_pct, 1)} & "
                            f"{r.share_same_onoff_all_origins:.2f} & {r.mean_sd_w_across_origins:.3f} \\\\")
    (OUT / "s2_multiorigin.tex").write_text(
        "\\begin{longtable}{@{}llrrrrrr@{}}\n"
        "\\caption{Multi-origin gates pooled over origins (all origins). Units: series $\\times$ origin; Worse: units worse "
        "than $S_1$; Gain: mean RMSE reduction against $S_1$ (\\%); Regret (\\%); Same: share of series with the same on/off "
        "decision at all origins; SD $w$: mean standard deviation of $w$ across origins.}\\label{tab:S-mo}\\\\\n"
        "\\toprule\nFirst stage & Gate & Units & Worse & Gain & Regret & Same & SD $w$ \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nFirst stage & Gate & Units & Worse & Gain & Regret & Same & SD $w$ \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n", encoding="utf-8")

    pl = pd.read_csv(A / "tab_panel_level.csv")
    rows = []
    for _, r in pl.iterrows():
        rows.append(f"{DS[r.dataset]} & {r.split} & {FS[r.first_stage]} & {int(r.n_blocks)} & {r.w_star:.1f} & "
                    f"{r.R2u_p10:.3f} & {r.sa_main_w:.1f} & {num(r.sa_main_chg_vs_s1_pct_orig, 1, sign=True)} & "
                    f"{num(r.scalar_chg_vs_s1_pct_orig, 1, sign=True)} \\\\")
    (OUT / "s3_panel_level.tex").write_text(
        "\\begin{longtable}{@{}lllrrrrrr@{}}\n"
        "\\caption{Panel-level decisions (one decision per first stage and split, as in the published AR-LRX; secondary "
        "decision unit). $w^*$: validation-optimal panel weight; $R^2_u$ p10: 10th bootstrap percentile; main $w$: weight "
        "of the main rule at panel level; changes against $S_1$ in \\% (original scale).}\\label{tab:S-panel}\\\\\n"
        "\\toprule\nDataset & Split & First stage & Blocks & $w^*$ & $R^2_u$ p10 & Main $w$ & Main vs $S_1$ & Scalar vs $S_1$ \\\\\n"
        "\\midrule\n\\endfirsthead\n\\toprule\nDataset & Split & First stage & Blocks & $w^*$ & $R^2_u$ p10 & Main $w$ & Main vs $S_1$ & Scalar vs $S_1$ \\\\\n\\midrule\n\\endhead\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{longtable}\n", encoding="utf-8")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    hypotheses()
    tradeoff()
    seeds()
    accuracy()
    runs()
    exploratory()
    supplementary()
    lines = ["% generated by tools/s5_01_paper_tables.py from the repository; do not edit by hand"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(MACROS)} macros, tables in {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
