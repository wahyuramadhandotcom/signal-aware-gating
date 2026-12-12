# Signal-aware gating for residual hybrid forecasting

Working title: *When Validation Gains Mislead: Signal-Aware Gating for Residual Hybrid
Forecasting across Pharmaceutical and Retail Demand Regimes.*

**Status: pre-registered.** The study plan `prereg/PREREGISTRATION.md` is frozen at
the git tag `prereg-v1` and archived on Zenodo, doi:10.5281/zenodo.25109070
(https://doi.org/10.5281/zenodo.25109070). It was
registered before any model was fitted on the confirmation datasets (M5, Favorita). The
confirmatory runs (`tools/s3_run.py --mode confirm`) refuse to run on a commit that does
not contain the tag. No confirmatory result exists yet.

## Question

Residual hybrid models add a second-stage correction to a first-stage forecast, and a
gate weight chosen on validation data decides how much of that correction is used.
Earlier work found that a validation gain predicts a test gain when the residuals carry
learnable signal, and does not when they do not. This repository develops and tests a
gating rule that uses the correction only when the residual signal is demonstrably
present, fixes that rule before seeing the confirmation data, and evaluates it on data
not used to design it.

| Group | Datasets | Role |
|---|---|---|
| Development | PharmaSales, Rossmann | the rule is examined here (exploratory) |
| Confirmation | M5, Favorita | the pre-registered rule is tested here |

## Relation to AR-LRX

The first-stage models, the residual hybrid, the experimental protocol (rules C1 to C8)
and the development results come from the AR-LRX repository, included as a git submodule
pinned to tag `v1.0-dissertation-code` (public code-only release, see decision D13r):

- code: `external/arlrx`
- paper: W. Ramadhan et al., AR-LRX: Robustness of Adaptive Residual Linear
  Regression-XGBoost Forecasting Across Pharmaceutical and Retail Demand Regimes,
  *International Journal of Intelligent Engineering and Systems*, 2026,
  doi:10.22266/ijies2026.1130.54

The AR-LRX code is used unchanged. New components (signal-aware and multi-origin gates,
an exponential smoothing first stage, M5 and Favorita builders) live in `src/sag/` and
`tools/`.

## Layout

```
external/arlrx/              AR-LRX submodule (tag v1.0-dissertation-code)
data/dev/arlrx_results/      copy of AR-LRX results/, incl. prediction archives (not tracked)
data/dev/arlrx_results.sha256  SHA-256 manifest of that copy (tracked)
data/raw/                    M5 and Favorita, downloaded by script (not tracked)
src/sag/                     new code
tools/                       scripts, numbered by stage (s1_*, s2_*, ...)
prereg/                      pre-registration (PREREGISTRATION.md, tag prereg-v1)
results/                     outputs of this repository
```

## Setup (reference machine: Windows, Python 3.10.11, CPU only)

```
git clone --recurse-submodules https://github.com/wahyuramadhandotcom/signal-aware-gating.git
cd signal-aware-gating
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tree-based models reproduce bit for bit only on the same operating system (see
`external/arlrx/REPRODUCE.md`, section 7). Every reported number comes from the
reference machine.

## Data

Competition and public datasets are **not redistributed** in this repository. Download
them from their sources (Rossmann, M5 and Favorita from Kaggle after accepting the
competition rules; PharmaSales from its Kaggle dataset page), put them unmodified in
`data/raw/<name>/`, and verify them against `data/manifests/<name>.sha256`.

## Development data

The prediction archives of AR-LRX are not tracked by git. Copy the `results/` folder of
an AR-LRX checkout at tag `v1.0-dissertation` that contains them to
`data/dev/arlrx_results/`, then verify the copy:

```
python tools/make_dev_manifest.py --check
```

The check must report `OK: 182 files`.

## Related publication

W. Ramadhan et al., Machine learning approaches for pharmaceutical demand forecasting:
a bibliometric and systematic review of methods and research trends, *Ingénierie des
Systèmes d'Information* 31(1):179-191, 2026, doi:10.18280/isi.310117.

## Licence

Code in this repository: MIT licence (`LICENSE`). Documents and result tables
(`prereg/`, `docs/`, `results/`): CC BY 4.0. The datasets are not part of this
repository and keep their own licences and competition rules.
