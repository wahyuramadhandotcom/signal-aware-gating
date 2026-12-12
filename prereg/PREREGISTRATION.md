# Pre-registration v1 (registered 2026-12-12)

**Status: REGISTERED.** This document is frozen at the git tag `prereg-v1` of this
repository and archived with the release of that tag on Zenodo. The DOI of the archive
is listed in `README.md` and in `docs/decision_log.md` (a document cannot hold the DOI
of its own archive). Registration took place before any model was fitted on a
confirmation dataset (M5, Favorita): only their training blocks were used, for the
pseudo-split tests of section 13. The confirmatory runner refuses to run on a commit
that does not contain the tag (section 11). This file is not edited after registration;
any later change to the study is a deviation and is reported as section 11 prescribes.

**Title (working).** When validation gains mislead: signal-aware gating for residual
hybrid forecasting across pharmaceutical and retail demand regimes.

**Authors.** Wahyu Ramadhan (Universitas Dian Nuswantoro; Universitas Islam Negeri
Mataram), Edi Noersasongko, Abdul Syukur, Moch Arief Soeleman (Universitas Dian
Nuswantoro). Corresponding author: wahyu@uinmataram.ac.id.

**Code.** github.com/wahyuramadhandotcom/signal-aware-gating (this repository);
AR-LRX code as submodule `external/arlrx` = github.com/wahyuramadhandotcom/arlrx-code,
tag `v1.0-dissertation-code`. The complete analysis code was tested end to end at commit
**9783315** (section 13); between that commit and the registration tag only documents and
result files change, which `git diff 9783315 prereg-v1 -- src tools external` (empty)
shows.

---

## 1. Background and development evidence

AR-LRX forecasts y = S1(x) + w * S2(x), where S1 is a first stage (linear, structural,
structural-linear, or ETS), S2 an XGBoost model of the cross-fitted residual, and the gate
weight w in {0, 0.1, ..., 1} is chosen on validation RMSE. In earlier work the validation
gain of the correction predicted the test gain on Rossmann (Pearson r = +0.96) but not on
PharmaSales (r = -0.90), where the residual carries no learnable signal.

A development group (PharmaSales, Rossmann) was used to design a gating rule that uses
the correction only when residual signal is demonstrably present. All development
analyses, their outputs and every design decision (D1 to D16, three of them post hoc on
development data) are in `results/stage1/` and `docs/decision_log.md`. The rule was
frozen on 2026-12-07 (D8). Summary of the development evidence for the main rule:

| Development set | Main rule | AR-LRX scalar gate |
|---|---|---|
| PharmaSales, primary split, 20 distinct configurations | 0 worse than S1 | 5 worse than S1 (worst +4.48%) |
| PharmaSales, 4 rolling origins, 128 cases | 0 worse than S1; same decision at all origins for 96.9% of configurations | 51 worse (worst +22.17%); 12.5% |
| Rossmann, primary split (9) and 4 origins (4) | identical to the scalar gate in 13 of 13 cases | |
| PharmaSales with ETS first stage, 20 distinct | 0 worse than ETS alone | 8 worse (worst +5.92%) |

The confirmation study tests whether these properties hold on data not used to design
the rule.

## 2. Research questions

- **RQ1.** Does the validation gain of the residual correction predict its test gain, and
  does that depend on residual signal as measured by the main rule?
- **RQ2.** Does the signal-aware gate reduce test-set accuracy loss relative to the
  AR-LRX scalar gate where residuals are noise, without losing accuracy where they are
  structured?
- **RQ3.** Does choosing w from several past origins make gate decisions more stable than
  choosing it from one validation block?
- **RQ4.** Does the rule keep these properties when the first stage is ETS?

## 3. Data (confirmation group)

Data are not redistributed (competition rules); files are verified against
`data/manifests/*.sha256`.

### 3.1 M5 (Kaggle, *M5 Forecasting - Accuracy*)
Builder `src/sag/m5.py`, audit `results/stage2/m5_audit.json` (decision D14):
70 series (store x department), daily, 2011-02-05 to 2016-05-22 after dropping the first
7 days, log1p target, features as in D14, structural keys Store = series, DayOfWeek,
Promo = SNAP day of the store's state. Leakage test passed.

### 3.2 Favorita (Kaggle, *Corporación Favorita Grocery Sales Forecasting*)
Preparation `tools/s2_10_favorita_prepare.py`, builder `src/sag/favorita.py`, audit
`results/stage2/favorita_audit.json` (decisions D21, D21a): store x product family,
daily, 2013-01-08 to 2017-08-15; 1,187 series kept (53 stores, 31 families); 542 series
with zero sales on more than half of their training days excluded; log1p target;
Sales_lag1 and Sales_roll7; promotion used only lagged by one day (train.csv records the
promotion flag only for items that sold); `transactions` not used; previous-day oil price;
holidays matched to the store; structural keys Store, DayOfWeek, Promo = holiday.
Leakage test passed.

### 3.3 Not part of this study
M5 item-level series (intermittent demand) are left to a separate study (decision D17).

## 4. Splits and forecast origins

- **Primary split:** chronological 70 / 15 / 15 by date (`protocol.chrono_split_bounds`).
  M5: train to 2014-10-19, validation 2014-10-20 to 2015-08-05 (290 days, 42 blocks),
  test 2015-08-06 to 2016-05-22 (291 days).
- **Rolling origins (RQ3), as exp07 for Rossmann:** four origins k = 0..3 (0 = latest);
  test block 42 days ending 42*k days before the last date; validation block the 84 days
  before it (12 blocks of 7 days); training block everything before (expanding).
  Code: `src/sag/origins.py`, which gives datasets identical to exp07's
  `rossmann_origin_dataset` on Rossmann (checked, decision D25). The series kept are those
  of the builder; origins do not re-select series.
- **Earthquake origin (Favorita, H5):** test block 2016-04-16 to 2016-05-27 (42 days),
  validation 2016-01-23 to 2016-04-15 (84 days); for the multi-origin gate, three earlier
  origins stepping back 42 days (test blocks starting 2016-03-05, 2016-01-23, 2015-12-12).
- Favorita primary split: train to 2016-03-28, validation 2016-03-29 to 2016-12-05
  (36 blocks; it contains the earthquake), test 2016-12-06 to 2017-08-15.
- One-step-ahead evaluation throughout (history features use observed values up to t-1).

## 5. Models

Protocol C1 to C8 of AR-LRX (tuning on validation only; refit on train + validation;
test predicted once; seed 42), unchanged AR-LRX code.

| Component | Specification |
|---|---|
| First stage S1 | linear; structural (hierarchical group mean over Store x DayOfWeek x Promo); structural-linear; ETS per series (`sag/ets_panel.py` for M5 and Favorita, `sag/ets_stage1.py` for PharmaSales; five candidate specifications chosen per series on validation; forward-only residuals over five chronological folds common to all series, fold 1 burn-in; decision D23) |
| Second stage S2 | XGBoost, grid `GRID_XGB_ARLRX` (n_estimators 300/900, max_depth 6/9, learning_rate 0.1/0.2, subsample 0.8, colsample 0.8, max_bin 256); residuals cross-fitted with 5 chronological folds |
| Gate grid | w in {0, 0.1, ..., 1.0}; predictions clipped at 0 |
| Reference models | seasonal naive (median over Store x DayOfWeek x Promo), XGBoost alone, LightGBM (`GRID_LIGHTGBM`, `subsample_freq = 1`), ETS alone per series |

Augmented variants (S1 as a feature of S2) are reported as secondary.

## 6. Gating rules

All rules use only validation data.

- **Main rule (`sa_main`, frozen).** Let r be the validation residual (y - S1) and c the
  S2 validation correction of the selected XGBoost configuration. Uncentred residual R2:
  R2u = 1 - sum((r - c)^2) / sum(r^2). Block bootstrap of R2u, 2,000 replicates; blocks are
  calendar blocks of 7 days counted from the first validation day of the panel, common to
  all series (panel level: series and 7-day blocks resampled independently); seed
  20261207 + the integer series code of the builder (`Store`), so a series keeps its seed
  under every first stage. The correction is used, with the validation-selected w*, only if
  (a) the 10th percentile of the bootstrap distribution of R2u is > 0 and (b) the
  validation rows fall in at least 10 blocks of 7 days; otherwise w = 0. Code:
  `src/sag/series_gate.py` (decision D24).
- **Comparators.** AR-LRX scalar gate (w*; at series level w*_i, see section 7; the
  panel's own w* is also reported); ungated (w = 1); binary (w in {0, 1} by
  validation RMSE); centred-R2 point and lower-bound rules; grid-median rule; uncentred
  point rule; uncentred 5th-percentile rule; soft gate (w* times the share of bootstrap
  replicates with R2u > 0).
- **Multi-origin gate (RQ3).** Per series i, at origin k, w minimises the mean over
  origins j = k..3 of RMSE_ij(w) / RMSE_ij(0) on the validation blocks; each block is
  scored with its own origin's stage-one prediction and the correction of the stage-two
  configuration selected on that origin's panel, on the model scale. **A+B (`main_mo`):**
  the main rule of origin k decides on or off; when on, w is the multi-origin w.
  Secondary: worst-case variant (largest ratio instead of the mean) and rolling-backtest
  variant (origin k's validation block and the test blocks of origins j > k). First grid
  value wins ties. A series needs its own validation block at origin k; earlier blocks
  it lacks (a store that opens late) are not used, and the number of blocks used is
  reported. Code: `src/sag/multi_origin.py` (decision D25).

## 7. Decision units

- **Primary: per series.** The panel S2 is trained once per configuration; each series i
  receives its own gate decision from its own validation block (w*_i and the main rule
  computed on series i). The correction of series i is the validation correction of the
  S2 configuration selected on the whole panel; w*_i minimises the validation RMSE of
  series i over the gate grid (first value wins ties). The scalar-gate comparator of H2,
  H3 and H7 is w*_i, so that it differs from the main rule only in the decision to use
  the correction. M5: 70 decisions per first stage and origin.
- **Secondary: panel level** (one decision per configuration, as in AR-LRX).
- Note: segment-level gates selected by cross-validation failed in AR-LRX (exp05d) under
  distribution shift between blocks; the main rule is expected to limit that harm. This is
  part of what is tested.

## 8. Outcomes

Per unit (series x first stage x origin):
- test RMSE on the original scale, change against S1 alone in %;
- regret: RMSE of the rule minus the RMSE of the best w on the test grid, in %;
- decision correctness: use of the correction (w > 0) agrees with whether w* beats w = 0
  on the test block;
- pooled: geometric mean of per-unit RMSE ratios; RMSSE (RMSE scaled by the in-sample
  one-step naive RMSE of the training block, original scale, differences between
  consecutive days only) for pooling across series. A series whose training block is
  constant has a zero naive RMSE; its RMSSE is undefined and it is left out of RMSSE
  pooling only, and counted.

## 9. Hypotheses and tests

Code: `src/sag/inference.py` (decision D26). Primary hypotheses: H2 and H3. All others
secondary. Every hypothesis is reported whatever the outcome.

**Analysis units and dependence.** Each confirmation dataset (M5, Favorita) is analysed
on its own. Decision units are series x first stage, on the series common to all four
first stages (section 11); the primary split is used for H1-H3, H6 and H7, the rolling
origins for H4 and the earthquake origins for H5. The same series under four first
stages shares its data, so the inference unit is the series: rank and sign tests use the
per-series mean over the series' qualifying units, and intervals and correlations use a
cluster bootstrap over series (2,000 replicates, percentile intervals, fixed seeds
20261208 + hypothesis number). Outcomes are on the original scale. Units whose
validation residual has zero variance are left out of H1-H3 (section 11). Wilcoxon tests
drop zero differences (zero_method "wilcox") and report how many series were non-zero.

**Decision rules.** H2 and H3 are supported overall only if supported in both datasets
(intersection-union; each at alpha = 0.05, no further adjustment). Secondary hypotheses
with a p-value (H4, H5, H5b, H6b, H7 in both datasets) form one Benjamini-Hochberg family
(q < 0.05); H1 and H6a are decided by their intervals.

| ID | Hypothesis | Test |
|---|---|---|
| H1 | Validation gain predicts test gain among units where the main rule uses the correction, and not among units where it does not | units with w*_i > 0; Spearman rho between validation gain and test gain (at w*_i) in the on and off groups; supported if the 5th percentile of the cluster-bootstrap distribution of rho_on is > 0 and the 95% interval of rho_on - rho_off lies above 0 |
| **H2** | On units where the main rule does not use the correction, it reduces the test RMSE change against S1 relative to the scalar gate | per unit d = (RMSE_main - RMSE_scalar) / RMSE_S1 x 100; Wilcoxon signed-rank test on the per-series mean of d, one-sided (d < 0); also reported: number of units worse than S1 under each rule |
| **H3** | Where the scalar gate's correction helps, the main rule gives up little of that gain | units where the scalar correction improves on S1 on the test block (the outcome of the comparator, not used by the rule); d as in H2 (>= 0 by construction: the loss from not using a helpful correction); supported if the upper limit of the 90% cluster-bootstrap interval of the mean of d is < 0.5% and fewer than 10% of these units have d > 2% |
| H4 | The multi-origin gate makes w more stable across origins than the single-block gate | per unit (series x first stage present at all four origins): SD of w (population SD) across origins, single block minus mo_val_mean; Wilcoxon on the per-series mean, one-sided (> 0) |
| H5 | Favorita, earthquake origin: the single-block gate has a larger regret than the multi-origin gate | earthquake test block, per unit regret(single) - regret(mo_val_mean); Wilcoxon on the per-series mean, one-sided (> 0). H5b: the same for the main rule vs A+B |
| H6a | With an ETS first stage, the main rule is not worse than ETS alone | ETS units; supported if the upper limit of the 90% cluster-bootstrap interval of the mean change against ETS alone is <= 0.5%; units worse than ETS alone reported |
| H6b | With an ETS first stage, residual signal remains for some series and the main rule then improves on ETS alone | ETS units where the main rule uses the correction; sign test (improved vs worse, ties dropped), one-sided |
| H7 | The main rule's on/off decisions are more often correct than the scalar gate's | per unit correctness (use of the correction agrees with whether w*_i beats w = 0 on the test block); Wilcoxon on the per-series mean of correct(main) - correct(scalar), one-sided (> 0); exact McNemar per first stage reported as description |

**Forecast-accuracy inference** (reported with every comparison of two forecasts):
Diebold-Mariano test with HLN correction per series (`protocol.diebold_mariano`); for
the panel, the procedures of the published AR-LRX inference (groupB_inference, checked
identical on Rossmann): loss differences averaged per date with Newey-West variance
(bandwidth floor(4 (T/100)^(2/9)) and 7), moving-block bootstrap over dates (7 and 14
days), cluster bootstrap over series, and the two-way bootstrap over series and 7-day
date blocks (2,000 replicates) of the relative RMSE difference.

## 10. Sensitivity analyses (pre-specified)

Main-rule percentile 5 and 20; minimum blocks 8 and 12; block length 14 days; centred R2
instead of uncentred; 1,000 and 5,000 bootstrap replicates; seeds 1 to 4 for S2 (primary
split). In every variant the minimum number of blocks is counted in blocks of 7 days (the
14-day variant changes only the bootstrap blocks).

## 11. Exclusions, failures and deviations

- A series whose validation residual has zero variance (floating-point zero: SD at most
  1e-12 times the mean absolute residual) is excluded from H1 to H3 and counted. Its
  centred R2 is undefined (centred rules do not use the correction); its uncentred R2 and
  decisions are kept and reported.
- A series with no validation rows in a split (a store that opens during the test block)
  cannot receive a per-series decision, and a series with no test rows has no outcome:
  both are excluded from the per-series analyses of that split and counted; the
  panel-level analysis keeps all rows (decision D24). This does not occur in the primary
  split of M5 or Favorita.
- ETS (decision D23): a series with fewer than 14 training days is excluded from the ETS
  analyses, one with fewer than 56 gets simple exponential smoothing (SES) only. For the
  forward-only residuals, rows of a fold with fewer than 14 earlier observations of the
  series are not used to train stage two; with fewer than 56, SES is used for that fold.
  Fit failure on a fold: SES for that fold; if SES fails too, the rows are not used. Fit
  failure on the final fit (train + validation): the series is excluded from the ETS
  analyses. Every case is counted and reported. Comparisons between first stages use the
  series and rows common to all first stages.
- Runs are performed on the reference machine (Windows, Python 3.10.11, packages in
  `requirements.txt`) with `tools/s3_run.py --mode confirm`, which refuses to run unless
  the tag `prereg-v1` is in the history of the checked-out commit and the working tree is
  clean; every job records the commit and environment, is written once (atomically), and
  is listed with its SHA-256 in `jobs_manifest.csv`; every run and failure is logged in
  `run_log.csv` (decision D27). Tables are assembled only by `tools/s3_analyse.py` from
  the stored jobs.
- Any deviation from this document is recorded in a "Deviations" section of the
  results report with its reason; none is applied silently.

## 12. Compute budget

Measured on the reference machine by the complete pseudo-split run at commit 9783315
(`results/stage3/pseudo_full/run_log.csv`; training blocks only): total job time 41.7 min
for M5 (53 jobs) and 504.4 min for Favorita (81 jobs). Per Favorita job, mean minutes:
linear, structural and structural-linear traces 5.8-6.2, ETS trace 12.4, XGBoost 5.5,
LightGBM 1.7, seasonal naive 0.03, AR-LRX-Aug 5.3-5.9. The confirmatory splits have
1.43-1.57 times as many training and validation rows as their pseudo counterparts
(earthquake origins 1.08-1.09), counted from dates and sizes only. Scaling each split's
measured time by its row ratio gives about 60 min for M5 and about 693 min (11.6 h) for
Favorita, about 12.6 h in total; with a 50% planning margin, about 19 h, run in batches of
three hours (`--max-hours 3`).

| Dataset | Splits (jobs) | Pseudo run, measured | Confirmatory run, estimated |
|---|---|---|---|
| M5 | primary + 4 rolling origins (53) | 41.7 min | about 60 min |
| Favorita | primary + 4 rolling + 4 earthquake origins (81) | 504.4 min | about 693 min |

Every batch writes its own log and result files; a batch that stops is resumed, never
rerun with changed settings.

Job plan (`src/sag/runner.py`, decision D27): per split the four first-stage traces with
their gate decisions and the references seasonal naive, XGBoost and LightGBM (ETS alone
is the stage one of the ETS trace); on the primary split also AR-LRX-Aug (structural and
structural-linear first stages) and the four traces with stage-two seeds 1 to 4. M5:
5 splits, 53 jobs; Favorita: 9 splits, 81 jobs. Runs are split into batches with
`--max-hours`.

## 13. Readiness at registration

No open item remained at registration. Closed in order: PharmaSales licence (CC BY-NC 4.0, D20); Favorita builder and
blind audit, H5 design (D21, D21a); runtime estimate (section 12); complete analysis code
written and tested end to end on the training blocks only (decision D22):

- components, each with its own checks against published results or hand computations and
  a pseudo-split run: panel ETS first stage (`sag/ets_panel.py`, D23), per-series and
  panel-level gate decisions (`sag/series_gate.py`, D24), forecast origins and
  multi-origin gate (`sag/origins.py`, `sag/multi_origin.py`, D25), inference
  (`sag/inference.py`, D26), runner and table assembly (`sag/runner.py`,
  `tools/s3_run.py`, `tools/s3_analyse.py`, D27);
- the complete pseudo-split run of both datasets with the final code (decision D28):
  commit 9783315, clean working tree, all 134 planned jobs (M5 53, Favorita 81) finished
  without failure between 2026-12-08 14:16 and 2026-12-09 07:56 on the reference
  machine; `results/stage3/pseudo_full/`: `run_log.csv` (every job: commit 9783315,
  dirty = False), `jobs_manifest.csv` (SHA-256 of all 134 job files, re-checked:
  no mismatch), and the analysis of both datasets (`analysis/structure_report.json`:
  every table complete and finite; all estimates masked in the tracked tables).
