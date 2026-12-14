# Signal-aware gating for residual hybrid forecasting

Code, run records and result tables of a pre-registered confirmatory study of signal-aware
gating for residual hybrid demand forecasting (M5 and Favorita).

- **Status:** confirmatory study completed. The study plan `prereg/PREREGISTRATION.md` was
  frozen at the git tag `prereg-v1` and archived on Zenodo before any model was fitted on
  the confirmation datasets (M5, Favorita): doi:10.5281/zenodo.25109070.
- **Results archive:** release `results-v1`, doi:10.5281/zenodo.25171726.
- **Confirmatory runs:** 134 jobs (53 M5, 81 Favorita), all from commit `04eabaa`, record
  in `results/stage3/confirm/run_log.csv`.
- **Every decision after registration** is logged in `docs/decision_log.md` (D1 to D39).
- **Assembled:** 14 December 2026.
- **Contact:** Wahyu Ramadhan, Universitas Islam Negeri Mataram, wahyu@uinmataram.ac.id.

## Special requirements (read first)

- **Same operating system for bit-identical results.** Tree-based models reproduce bit for
  bit only on the same operating system (`external/arlrx/REPRODUCE.md`, section 7). All
  reported numbers come from the reference machine below (Windows). On Linux the analysis
  of the stored jobs agrees to machine precision (decision D37a), but re-fitted models can
  differ slightly.
- **Runtime.** Re-running all confirmatory jobs takes about 13 hours on the reference
  machine (M5 about 1.1 h, Favorita about 12.1 h). Runs are resumable (`--max-hours`).
- **Data are not redistributed.** The four datasets must be downloaded from Kaggle (see
  Data). The job stores (prediction arrays, about 1.4 GB) are not published because they
  are derived from these data; they are rebuilt by the runner, and their SHA-256 are in
  `results/stage3/confirm/jobs_manifest.csv`.
- No GPU, no special memory or parallel set-up is needed (`--n-jobs` is optional).

## Computing environment

| Item | Reference machine |
|---|---|
| Operating system | Windows (platform string `Windows-10-10.0.22621-SP0`) |
| Processor | Intel Core i7-6700T, 2.8 GHz, CPU only |
| Language | Python 3.10.11 |
| Packages | exact versions in `requirements.txt` (numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, xgboost 3.2.0, lightgbm 4.7.0, statsmodels 0.14.6, matplotlib 3.10.9, tabulate 0.9.0, py7zr 1.1.4) |
| Seed | 42 (stage-two seeds 1 to 4 in the seed sensitivity analysis) |

Recreate the environment:

```
git clone --recurse-submodules https://github.com/wahyuramadhandotcom/signal-aware-gating.git
cd signal-aware-gating
python -m venv .venv
.venv\Scripts\activate          (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## Repository structure

```
external/arlrx/     AR-LRX code, git submodule pinned to tag v1.0-dissertation-code
src/sag/            new components: signal-aware and multi-origin gates, ETS first stage,
                    M5 and Favorita panel builders, origins, inference (H1 to H7)
tools/              scripts, numbered by stage (s1_* development, s2_* data and checks,
                    s3_* confirmatory runs and analysis, s4_* summaries and checks,
                    s5_* figure and paper tables)
prereg/             pre-registration (frozen at tag prereg-v1)
data/manifests/     SHA-256 manifests of the raw data (tracked)
data/raw/           raw datasets (not tracked; downloaded by the user)
data/dev/           copy of the AR-LRX results used in development (not tracked)
results/stage1/     development analyses (PharmaSales, Rossmann)
results/stage2/     data audits, runtime pilot, code checks on pseudo splits
results/stage3/     runner checks, pseudo runs and the confirmatory runs (confirm/)
results/stage4/     sensitivity summaries, exploratory diagnosis, decision check
results/figures/    Figure 1 of the paper
results/paper_tables/  LaTeX tables and number macros of the paper
docs/decision_log.md   every decision with date and reason
```

## Data

| Dataset | Role | Source | Files expected in | Manifest |
|---|---|---|---|---|
| PharmaSales | development | Kaggle dataset "Pharma sales data", doi:10.34740/KAGGLE/DS/466126 | `data/raw/pharma-sales/` | `data/manifests/pharma_sales.sha256` |
| Rossmann | development | https://www.kaggle.com/competitions/rossmann-store-sales | `data/raw/rossmann/` | `data/manifests/rossmann.sha256` |
| M5 | confirmation | https://www.kaggle.com/competitions/m5-forecasting-accuracy | `data/raw/m5/` (the zip as downloaded) | `data/manifests/m5.sha256` |
| Favorita | confirmation | https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting | `data/raw/favorita/` (the zip as downloaded) | `data/manifests/favorita.sha256` |

The competition data may be used for research but not redistributed (competition rules,
sections 7A and 7B); downloading them requires a Kaggle account and accepting the rules.
No cost is involved. Put the files unmodified in the folders above, then:

```
python tools/s2_00_m5_manifest.py          # unpack M5 and check it (--check to verify only)
python tools/s2_10_favorita_prepare.py     # unpack Favorita, check it, aggregate to
                                           # store x family x day (data/raw/favorita/derived/)
```

The panels (70 M5 store x department series; 1,187 Favorita store x family series) are
built from these files inside the runner by `src/sag/m5.py` and `src/sag/favorita.py`;
the leakage audits are `tools/s2_01_m5_audit.py` and `tools/s2_11_favorita_audit.py`.

**Development data.** Stage 1 uses the prediction archives of the AR-LRX study, which are
not tracked by git. They are rebuilt by running the AR-LRX code (`external/arlrx`,
`REPRODUCE.md`) on PharmaSales and Rossmann and copying its `results/` folder to
`data/dev/arlrx_results/`; `python tools/make_dev_manifest.py --check` must then report
`OK: 182 files`. The development results themselves are tracked in `results/stage1/`
(except the large `.npz` traces).

## Reproducing the confirmatory results

```
python tools/s3_run.py --mode confirm --dataset m5 --n-jobs 4
python tools/s3_run.py --mode confirm --dataset favorita --n-jobs 4 --max-hours 3   (repeat until done)
python tools/s3_analyse.py --mode confirm                 # hypotheses and tables
python tools/s4_00_sensitivity_summary.py                 # sensitivity summaries
python tools/s4_01_ets_favorita_diagnosis.py              # exploratory (Section 6)
python tools/s4_03_check_decisions.py                     # re-derives the decisions
python tools/s5_00_fig_f2_tradeoff.py                     # figure
python tools/s5_01_paper_tables.py                        # LaTeX tables and numbers
```

The runner refuses confirmatory runs on a commit that does not contain the tag
`prereg-v1`. To compare a new job store with the reported one, use
`python tools/s4_02_compare_runs.py --a results/stage3/confirm --b <new store>`
(field by field; arrays must be bit-identical).

## Where each table and figure comes from

| Paper | File | Script |
|---|---|---|
| Table 1 (development evidence) | `results/stage1/s1b_rules.csv`, `s1c_stability.csv`, `s1g_rules.csv`; registration section 1 | `tools/s1b_dev_analysis.py`, `s1c_origin_analysis.py`, `s1g_ets_analysis.py` |
| Table 2 (datasets and splits) | `results/stage2/m5_audit.json`, `favorita_audit.json`; `src/sag/origins.py` | `tools/s2_01_m5_audit.py`, `s2_11_favorita_audit.py` |
| Table 3 (hypotheses) | registration section 9 | none (abridged text) |
| Table 4 (hypothesis tests) | `results/stage3/confirm/analysis/tab_hypotheses.csv` -> `results/paper_tables/t4_hypotheses.tex` | `tools/s3_analyse.py`, `s5_01_paper_tables.py` |
| Table 5 (protection and opportunity) | `results/stage4/sensitivity_rules.csv` -> `t5_tradeoff.tex` | `tools/s4_00_sensitivity_summary.py`, `s5_01_paper_tables.py` |
| Table 6 (seeds) | `results/stage4/sensitivity_seeds.csv` -> `t6_seeds.tex` | `tools/s4_00_sensitivity_summary.py`, `s5_01_paper_tables.py` |
| Table 7 (accuracy) | `results/stage3/confirm/analysis/tab_accuracy.csv` -> `t7_accuracy.tex` | `tools/s3_analyse.py`, `s5_01_paper_tables.py` |
| Figure 1 (trade-off) | `results/figures/f2_protection_opportunity.pdf` | `tools/s5_00_fig_f2_tradeoff.py` |
| Section 6 numbers | `results/stage4/ets_favorita_*` | `tools/s4_01_ets_favorita_diagnosis.py` |
| Supplementary Tables S1 to S3 | `tab_accuracy.csv`, `tab_multiorigin.csv`, `tab_panel_level.csv` -> `s1_*.tex` to `s3_*.tex` | `tools/s3_analyse.py`, `s5_01_paper_tables.py` |
| Numbers in the text | `results/paper_tables/numbers.tex` | `tools/s5_01_paper_tables.py` |

## Related publications

- W. Ramadhan et al., AR-LRX: Robustness of adaptive residual linear regression-XGBoost
  forecasting across pharmaceutical and retail demand regimes, *International Journal of
  Intelligent Engineering and Systems* 19(11), 2026, doi:10.22266/ijies2026.1130.54 (the
  AR-LRX code in `external/arlrx` is used unchanged).
- W. Ramadhan et al., Machine learning approaches for pharmaceutical demand forecasting: a
  bibliometric and systematic review of methods and research trends, *Ingénierie des
  Systèmes d'Information* 31(1):179-191, 2026, doi:10.18280/isi.310117.

## Licence

Code: MIT licence (`LICENSE`). Documents and result tables (`prereg/`, `docs/`,
`results/`): CC BY 4.0. The datasets are not part of this repository and keep their own
licences and competition rules.
