"""Analysis and table assembly from the runner's job store (plan section 1J step 5, D27).

Reads every job of the plan (refuses to run on an incomplete store), then per dataset:
  * hypotheses H1-H7 (`sag.inference`), primary split / rolling origins / earthquake
    origins, finalised over the datasets (BH family, intersection-union);
  * tab_rules        all 19 gating rules per first stage, primary split (`rule_summary`);
  * tab_accuracy     the main-rule hybrid of every first stage against S1 alone, the
                     per-series scalar gate, the panel scalar gate (AR-LRX as published),
                     ETS alone, XGBoost, LightGBM, seasonal naive and AR-LRX-Aug, on the
                     series common to all first stages, original scale: RMSE, relative
                     difference with the published panel inference (DM, date-aggregated
                     Newey-West DM, four bootstraps), geometric mean of per-series RMSE
                     ratios, mean RMSSE, per-series DM counts;
  * tab_multiorigin  multi-origin gates per first stage (`multi_origin.summary`), rolling
                     origins (all four and 0-2) and, for Favorita, earthquake origins;
  * tab_seeds        main rule and scalar gate under stage-two seeds 42 and 1-4;
  * tab_panel_level  panel-level decisions (secondary unit) of every trace job;
  * tab_counts       series decided and excluded, zero-variance residuals, undefined
                     naive scales, ETS bookkeeping, per split and first stage.

Mode `confirm`: tables are written as CSV and Markdown to <store>/analysis/.
Mode `pseudo` (D22): every value that is not an identifier or a count is masked ("#")
after the structure check, so no estimate leaves the run; the structure report lists
shapes and non-finite values.

    python tools/s3_analyse.py --mode pseudo --dataset m5
    python tools/s3_analyse.py --mode confirm
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_run import store_tag                                        # noqa: E402
from sag import inference as I                                     # noqa: E402
from sag import multi_origin as MO                                 # noqa: E402
from sag import runner as R                                        # noqa: E402
from sag import series_gate as SG                                  # noqa: E402
from sag.trace import P                                            # noqa: E402

warnings.filterwarnings("ignore")
ID_COLS = {"dataset", "split", "first_stage", "rule", "gate", "family", "hypothesis", "test", "comparison",
           "model_a", "model_b", "scope", "seed", "origins", "status"}
# columns that may legitimately be NaN (documented): obs DM when two forecasts coincide on
# every row; hypothesis fields that a given test does not produce; decision accuracy of
# the soft gate; ETS-only counts on other first stages
ALLOWED_NAN = {"obs_DM", "obs_p", "ci_lo", "ci_hi", "statistic", "p", "q_bh", "decision_accuracy",
               "ets_n_ok", "ets_n_ses_only", "ets_n_excluded", "supported", "estimate", "n_series", "n_units",
               "dm_n_undefined_identical"}


class Jobs:
    def __init__(self, store, dataset):
        self.store, self.dataset, self._c = store, dataset, {}

    def __call__(self, split, comp, seed=R.BASE_SEED):
        k = (split, comp, seed)
        if k not in self._c:
            self._c[k] = self.store.load(R.Job(self.dataset, split, comp, seed))
        return self._c[k]

    def drop(self):
        self._c.clear()


# --------------------------------------------------------------------------- tables
def tab_rules(J, dataset):
    out = []
    for fs in R.TRACE_STAGES:
        s = SG.rule_summary(J("primary", fs)["decisions"])
        out.append(s.assign(dataset=dataset, split="primary", first_stage=fs))
    return pd.concat(out, ignore_index=True)


def _keyed(series, days, values, name):
    return pd.DataFrame({"series": np.asarray(series), "day": np.asarray(days, np.int64), name: np.asarray(values, float)})


def tab_accuracy(J, dataset, common, B):
    base = J("primary", "structural")["trace"]
    keys = _keyed(base["series_test"], base["days_test"], base["y_test"], "y")
    keys = keys[keys.series.isin(common)].reset_index(drop=True)
    cols = {}
    for fs in R.TRACE_STAGES:
        job = J("primary", fs)
        tr, dec = job["trace"], job["decisions"]
        cols[f"S1[{fs}]"] = _keyed(tr["series_test"], tr["days_test"], np.maximum(tr["s1_test"], 0.0), "v")
        cols[f"main[{fs}]"] = _keyed(tr["series_test"], tr["days_test"], I.rule_test_predictions(tr, dec, "sa_main"), "v")
        cols[f"scalar[{fs}]"] = _keyed(tr["series_test"], tr["days_test"], I.rule_test_predictions(tr, dec, "scalar"), "v")
        cols[f"panel_scalar[{fs}]"] = _keyed(tr["series_test"], tr["days_test"], tr["test_pred"], "v")
    for c in R.REFERENCES + R.AUGMENTED:
        job = J("primary", c)
        cols[c] = _keyed(job["series_test"], job["days_test"], job["test_pred"], "v")
    frame = keys.copy()
    for name, df in cols.items():
        frame = frame.merge(df.rename(columns={"v": name}), on=["series", "day"], how="left")
    if frame.drop(columns=["series", "day"]).isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError(f"{dataset}: predictions missing on common rows: {bad}")
    y = np.expm1(frame.y.to_numpy())
    pred = {k: np.expm1(frame[k].to_numpy()) for k in cols}
    idx = I.panel_index(frame.series.to_numpy(), frame.day.to_numpy())
    draws = I.panel_draws(idx, B=B, seed=P.SEED)
    naive = J("primary", "structural")["decisions"].set_index("series")["naive_scale"]
    ser = frame.series.to_numpy()
    out = []
    for fs in R.TRACE_STAGES:
        a = f"main[{fs}]"
        refs = [f"S1[{fs}]", f"scalar[{fs}]", f"panel_scalar[{fs}]", "S1[ets]"] + list(R.REFERENCES + R.AUGMENTED)
        refs = list(dict.fromkeys(refs))            # S1[ets] once for the ETS first stage
        for b in refs:
            row = {"dataset": dataset, "split": "primary", "first_stage": fs, "model_a": a, "model_b": b,
                   "comparison": f"{a} vs {b}"}
            row.update(I.panel_compare(y, pred[a], pred[b], idx, draws))
            rs = pd.DataFrame({"s": ser, "ea": (y - pred[a]) ** 2, "eb": (y - pred[b]) ** 2}).groupby("s").mean() ** 0.5
            ratio = rs.ea / rs.eb
            ok = np.isfinite(ratio) & (ratio > 0)
            row["geo_mean_series_rmse_ratio"] = float(np.exp(np.mean(np.log(ratio[ok])))) if ok.any() else np.nan
            row["n_series_ratio_undefined"] = int((~ok).sum())
            sc = naive.reindex(rs.index)
            row["mean_rmsse_a"] = float((rs.ea / sc).mean(skipna=True))
            row["mean_rmsse_b"] = float((rs.eb / sc).mean(skipna=True))
            row["n_series_rmsse_undefined"] = int(sc.isna().sum())
            fa = fb = same = 0
            for s in np.unique(ser):
                m = ser == s
                if np.array_equal(pred[a][m], pred[b][m]):
                    same += 1
                    continue
                t = I.dm_hln(y[m], pred[a][m], pred[b][m])
                if np.isfinite(t["p_value"]) and t["p_value"] < I.ALPHA:
                    fa += t["DM"] < 0
                    fb += t["DM"] > 0
            row.update(dm_n_series_favour_a=int(fa), dm_n_series_favour_b=int(fb), dm_n_undefined_identical=int(same))
            out.append(row)
    return pd.DataFrame(out)


def tab_multiorigin(mo_tabs, dataset, family):
    out = []
    for fs, mo in mo_tabs.items():
        for scope, ors in (("all origins", [0, 1, 2, 3]), ("origins 0-2", [0, 1, 2])):
            out.append(MO.summary(mo, I.SFX, ors).assign(dataset=dataset, first_stage=fs, family=family, scope=scope))
    return pd.concat(out, ignore_index=True)


def tab_seeds(J, dataset):
    out = []
    for fs in R.TRACE_STAGES:
        for seed in (R.BASE_SEED,) + R.SEEDS:
            s = SG.rule_summary(J("primary", fs, seed)["decisions"], rules=["sa_main", "scalar", "panel_scalar"])
            out.append(s.assign(dataset=dataset, first_stage=fs, seed=str(seed)))
    return pd.concat(out, ignore_index=True)


def tab_panel_and_counts(J, dataset):
    panel, counts = [], []
    for sp in R.splits(dataset):
        for fs in R.TRACE_STAGES:
            job = J(sp, fs)
            p, dec = job["panel"], job["decisions"]
            panel.append({"dataset": dataset, "split": sp, "first_stage": fs, "n_series": p["n_series"],
                          "n_blocks": p["n_blocks"], "w_star": p["w_star"], "R2u_p10": p["R2u_p10"],
                          "sa_main_w": p["sa_main_w"],
                          "sa_main_chg_vs_s1_pct_orig": p["sa_main_chg_vs_s1_pct_orig"],
                          "scalar_chg_vs_s1_pct_orig": p["scalar_chg_vs_s1_pct_orig"],
                          "sa_main_regret_pct_orig": p["sa_main_regret_pct_orig"],
                          "scalar_regret_pct_orig": p["scalar_regret_pct_orig"]})
            es = job.get("ets_summary", {})
            counts.append({"dataset": dataset, "split": sp, "first_stage": fs, "n_series": int(len(dec)),
                           "n_excluded_no_validation": len(job["excluded"]["no_validation_rows"]),
                           "n_excluded_no_test": len(job["excluded"]["no_test_rows"]),
                           "n_zero_var_residual": int(dec.zero_var_residual.sum()),
                           "n_naive_scale_undefined": int(dec.naive_scale.isna().sum()),
                           "n_below_min_blocks": int((dec.n_blocks < SG.MIN_BLOCKS).sum()),
                           "n_blocks_min": int(dec.n_blocks.min()), "n_blocks_max": int(dec.n_blocks.max()),
                           "ets_n_ok": es.get("n_ok", np.nan), "ets_n_ses_only": es.get("n_ses_only_short_train", np.nan),
                           "ets_n_excluded": sum(es.get("n_excluded_by_status", {}).values()) if es else np.nan})
        J.drop()
    return pd.DataFrame(panel), pd.DataFrame(counts)


# ---------------------------------------------------------------------- per dataset
def analyse_dataset(store, dataset, B):
    J = Jobs(store, dataset)
    tabs = {fs: J("primary", fs)["decisions"] for fs in R.TRACE_STAGES}
    primary = I.primary_units(tabs)
    common = np.sort(primary.series.unique())
    families = {"rolling": [f"roll{k}" for k in range(4)]}
    if dataset == "favorita":
        families["earthquake"] = [f"eq{k}" for k in range(4)]
    mo_units, mo_tab = {}, []
    for fam, sps in families.items():
        mt = {fs: MO.multi_origin_decisions([J(s, fs)["trace"] for s in sps], [J(s, fs)["decisions"] for s in sps])
              for fs in R.TRACE_STAGES}
        mo_units[fam] = I.multi_origin_units(mt)
        mo_tab.append(tab_multiorigin(mt, dataset, fam))
        J.drop()
    hyp = I.run_dataset(dataset, primary, mo_units["rolling"], mo_units.get("earthquake"), B=B)
    tables = {"rules": tab_rules(J, dataset), "accuracy": tab_accuracy(J, dataset, common, B),
              "multiorigin": pd.concat(mo_tab, ignore_index=True), "seeds": tab_seeds(J, dataset)}
    J.drop()
    tables["panel_level"], tables["counts"] = tab_panel_and_counts(J, dataset)
    return hyp, tables


# ------------------------------------------------------------------------- outputs
def keep_col(c: str) -> bool:
    return c in ID_COLS or c.startswith("n_") or c in ("n", "nw_lag_rule")


def structure(df: pd.DataFrame) -> dict:
    num = df.select_dtypes("number")
    bad = [c for c in num.columns if c not in ALLOWED_NAN and not np.all(np.isfinite(num[c]))]
    return {"shape": list(df.shape), "non_finite_unexpected": bad,
            "nan_counts_allowed": {c: int(num[c].isna().sum()) for c in num.columns if c in ALLOWED_NAN and num[c].isna().any()}}


def mask(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if not keep_col(c):
            out[c] = np.where(pd.isna(df[c]), "NaN", "#")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pseudo", "confirm"), required=True)
    ap.add_argument("--dataset", choices=["m5", "favorita", "all"], default="all")
    ap.add_argument("--store-ids", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--root", default=None)
    ap.add_argument("--n-boot", type=int, default=I.N_BOOT)
    args = ap.parse_args()
    t0 = time.time()
    ids = [int(x) for x in args.store_ids.split(",")] if args.store_ids else None
    store = R.Store(args.mode, store_tag(ids, args.quick), root=args.root)
    names = ["m5", "favorita"] if args.dataset == "all" else [args.dataset]
    missing = [j.id for n in names for j in R.plan(n) if not store.done(j)]
    if missing:
        print(f"store incomplete: {len(missing)} jobs missing, e.g. {missing[:3]}; run tools/s3_run.py first")
        return 3
    hyps, tables = [], {}
    for n in names:
        h, t = analyse_dataset(store, n, args.n_boot)
        hyps.append(h)
        for k, v in t.items():
            tables.setdefault(k, []).append(v)
        print(f"{n}: analysed", flush=True)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in tables.items()}
    tables["hypotheses"] = I.finalise(pd.concat(hyps, ignore_index=True))
    od = store.root / "analysis"
    od.mkdir(parents=True, exist_ok=True)
    report = {"mode": args.mode, "datasets": names, "n_boot": args.n_boot, "git": R.git_state(),
              "tables": {k: structure(v) for k, v in tables.items()}}
    for k, v in tables.items():
        out = mask(v) if args.mode == "pseudo" else v
        out.to_csv(od / f"tab_{k}.csv", index=False)
        if args.mode == "confirm":
            (od / f"tab_{k}.md").write_text(v.to_markdown(index=False, floatfmt=".4g"), encoding="utf-8")
    report["all_structures_ok"] = all(not s["non_finite_unexpected"] for s in report["tables"].values())
    report["runtime_min"] = round((time.time() - t0) / 60, 2)
    report["environment"] = P.environment_stamp()
    (od / "structure_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in report["tables"].items()}, indent=1))
    print(f"\nall structures ok: {report['all_structures_ok']}, {report['runtime_min']} min; tables in {od}")
    return 0 if report["all_structures_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
