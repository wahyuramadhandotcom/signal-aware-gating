"""Confirmatory runner: job plan, split construction, job execution and a resumable,
atomic job store (plan section 1J step 5; pre-registration sections 4, 5, 12; D27).

Plan per dataset (pre-registration sections 5 and 12):
  splits      primary; rolling origins roll0..roll3; Favorita also eq0..eq3 (earthquake
              origin eq0 and the three earlier origins);
  every split the four first-stage traces (linear, structural, struct_linear: AR-LRX code
              via `sag.trace.trace_arlrx`; ets: `sag.ets_panel`), each followed by the
              per-series and panel-level decisions of `sag.series_gate`; and the reference
              models seasonal naive (store x day of week x key median), XGBoost alone and
              LightGBM (`subsample_freq = 1`), with the unchanged AR-LRX code; ETS alone is
              the stage one of the ets trace;
  primary     also AR-LRX-Aug (stage one as a feature of stage two) for the structural
              and structural-linear first stages, and the four traces again with stage-two
              seeds 1 to 4 (sensitivity, section 10).
M5: 5 splits, 53 jobs; Favorita: 9 splits, 81 jobs.

Modes
  pseudo   the dataset is restricted to its training block (D22): primary = the
           training block re-split 70/15/15, roll0..3 = rolling origins inside it,
           eq0..3 = origins ending 21 days before its last day (a stand-in that only
           exercises the code path). Real validation and test blocks are never touched.
  confirm  the registered study. Refused unless the tag `prereg-v1` is an ancestor of HEAD
           and the working tree is clean outside results/stage3/ (`confirm_allowed`).

Job store: results/stage3/<mode>[<tag>]/jobs/<dataset>/<split>/<component>.pkl (git-ignored:
prediction arrays), written to a temporary file and renamed, so a stopped run never
leaves a partial job; run_log.csv (one line per finished or failed job, tracked) and
jobs_manifest.csv (SHA-256 of every job file, tracked).
"""
from __future__ import annotations

import csv
import hashlib
import os
import subprocess
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from sag import ets_panel as EP
from sag import origins as OR
from sag import series_gate as SG
from sag.datasets import pseudo_primary
from sag.paths import RESULTS, ROOT
from sag.trace import A, P, trace_arlrx

TRACE_STAGES = ("linear", "structural", "struct_linear", "ets")
REFERENCES = ("seasonal_naive", "xgboost", "lightgbm")
AUGMENTED = ("aug_structural", "aug_struct_linear")
SEEDS = (1, 2, 3, 4)
BASE_SEED = 42
PSEUDO_EQ_OFFSET_DAYS = 21
KEEP = ("gate_grid", "g_best", "w_best", "val_rmse", "resid_r2", "y_val", "s1_val", "corrections_val",
        "y_test", "s1_test", "correction_test", "test_pred", "series_val", "days_val", "series_test", "days_test")


# ----------------------------------------------------------------------------- plan
@dataclass(frozen=True)
class Job:
    dataset: str
    split: str
    component: str
    seed: int = BASE_SEED

    @property
    def id(self) -> str:
        s = "" if self.seed == BASE_SEED else f"@seed{self.seed}"
        return f"{self.dataset}/{self.split}/{self.component}{s}"

    @property
    def kind(self) -> str:
        if self.component in TRACE_STAGES:
            return "trace"
        return "augmented" if self.component in AUGMENTED else "reference"


def splits(dataset: str) -> List[str]:
    s = ["primary"] + [f"roll{k}" for k in range(OR.N_ORIGINS)]
    if dataset == "favorita":
        s += [f"eq{k}" for k in range(OR.N_ORIGINS)]
    return s


def plan(dataset: str) -> List[Job]:
    jobs = []
    for sp in splits(dataset):
        jobs += [Job(dataset, sp, c) for c in TRACE_STAGES + REFERENCES]
        if sp == "primary":
            jobs += [Job(dataset, sp, c) for c in AUGMENTED]
            jobs += [Job(dataset, sp, c, s) for s in SEEDS for c in TRACE_STAGES]
    return jobs


# --------------------------------------------------------------------------- splits
def split_dataset(d, split: str, mode: str):
    """Dataset of one split; `d` is the full dataset of the builder."""
    if mode == "pseudo":
        if split == "primary":
            return pseudo_primary(d), {"split": split}
        base = OR.training_block_only(d)
    elif mode == "confirm":
        if split == "primary":
            return d, {"split": split}
        base = d
    else:
        raise ValueError(mode)
    k = int(split[-1])
    if split.startswith("roll"):
        ds, meta = OR.rolling_origins(base)[k]
    elif split.startswith("eq"):
        if mode == "confirm":
            ds, meta = OR.earthquake_origins(base)[k]
        else:
            last = pd.to_datetime(base.frame[base.date_col]).max()
            ds, meta = OR.origins_ending(base, last - pd.Timedelta(days=PSEUDO_EQ_OFFSET_DAYS))[k]
    else:
        raise ValueError(split)
    return ds, {"split": split, **meta}


def split_dates(ds) -> Dict[str, str]:
    dd = pd.to_datetime(ds.frame[ds.date_col])
    return {"train": [str(dd.iloc[0].date()), str(dd.iloc[ds.i_train_end - 1].date())],
            "validation": [str(dd.iloc[ds.i_train_end].date()), str(dd.iloc[ds.i_val_end - 1].date())],
            "test": [str(dd.iloc[ds.i_val_end].date()), str(dd.iloc[-1].date())]}


# ------------------------------------------------------------------------------ run
def set_seed(seed: int) -> None:
    """As exp07 `set_seed`: every tree learner reads protocol.SEED at call time."""
    P.SEED = int(seed)
    P.set_global_seed(int(seed))


def _ids(ds):
    fr = ds.frame
    days = SG.to_days(fr[ds.date_col])
    s = fr["Store"].to_numpy()
    return {"series_test": s[ds.i_val_end:], "days_test": days[ds.i_val_end:],
            "series_val": s[ds.i_train_end:ds.i_val_end], "days_val": days[ds.i_train_end:ds.i_val_end]}


def run_job(job: Job, ds, n_jobs: int = 1, grid=None, lgbm_grid=None) -> Dict:
    """Execute one job on its split dataset. Seeds are set for the job and always
    restored to BASE_SEED afterwards."""
    from src.experiments import baselines as B
    grid = A.GRID_XGB_ARLRX if grid is None else grid
    lgbm_grid = B.GRID_LIGHTGBM if lgbm_grid is None else lgbm_grid
    t0 = time.time()
    set_seed(job.seed)
    try:
        out = {"job": job.id, "kind": job.kind, "component": job.component, "seed": job.seed}
        if job.kind == "trace":
            if job.component == "ets":
                tr = EP.trace_panel_dataset(ds, grid, sp=7, n_jobs=n_jobs)
                out["ets_summary"] = tr["ets_summary"]
                out["ets_series_table"] = tr["series_table"]
            else:
                tr = SG.attach_ids(trace_arlrx(ds, job.component, grid), ds)
            tr = {k: tr[k] for k in KEEP}
            dec = SG.series_decisions(tr, naive_scale=SG.naive_scales_from_dataset(ds))
            out.update(trace=tr, decisions=dec, excluded=dict(dec.attrs["excluded_series"]),
                       panel=SG.panel_decision(tr), n_series=int(len(dec)))
        elif job.kind == "reference":
            if job.component == "seasonal_naive":
                row = P.rossmann_seasonal_naive(ds)
            elif job.component == "xgboost":
                row = P.run_model("XGBoost", P.fp_xgboost, ds, grid)
            else:
                row = P.run_model("LightGBM", B.fp_lightgbm, ds, lgbm_grid)
            out.update(test_pred=np.asarray(row["_test_pred"], float), params=row.get("params", "{}"),
                       **{k: v for k, v in _ids(ds).items() if k.endswith("_test")})
        else:
            stage = job.component.replace("aug_", "")
            row = A.run_arlrx_segmented(f"AR-LRX-Aug [{stage}]", ds, stage, grid, schemes=("global",),
                                        augment_stage1=True)
            out.update(test_pred=np.asarray(row["_test_pred"], float), gate_w=float(row["gate_w"]),
                       params=row.get("params", "{}"),
                       **{k: v for k, v in _ids(ds).items() if k.endswith("_test")})
        out["y_test"] = np.asarray(ds.y_test, float) if job.kind != "trace" else out["trace"]["y_test"]
        out["runtime_min"] = round((time.time() - t0) / 60, 3)
        return out
    finally:
        set_seed(BASE_SEED)


# ---------------------------------------------------------------------------- store
def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def git_state() -> Dict:
    dirty = [l for l in _git("status", "--porcelain").splitlines()
             if l.strip() and "results/stage3/" not in l.replace("\\", "/")]
    tag = _git("rev-parse", "--verify", "--quiet", "prereg-v1^{commit}")
    anc = bool(tag) and subprocess.run(["git", "merge-base", "--is-ancestor", tag, "HEAD"], cwd=ROOT,
                                       capture_output=True).returncode == 0
    return {"commit": _git("rev-parse", "HEAD"), "dirty_files": dirty, "prereg_tag": tag, "tag_is_ancestor": anc}


def confirm_allowed(state: Dict) -> tuple:
    """(allowed, reason). The confirmatory study runs only on code at or after the
    registration tag, from a clean working tree."""
    if not state.get("prereg_tag"):
        return False, "tag prereg-v1 not found: register first (plan step 7)"
    if not state.get("tag_is_ancestor"):
        return False, "HEAD does not contain the tag prereg-v1"
    if state.get("dirty_files"):
        return False, f"working tree not clean: {state['dirty_files'][:3]}"
    return True, "ok"


class Store:
    def __init__(self, mode: str, tag: str = "", root: Optional[Path] = None):
        self.root = Path(root) if root else RESULTS / "stage3" / f"{mode}{tag}"
        self.jobs = self.root / "jobs"
        self.log = self.root / "run_log.csv"

    def path(self, job: Job) -> Path:
        return self.jobs / job.dataset / job.split / f"{job.component}{'' if job.seed == BASE_SEED else f'@seed{job.seed}'}.pkl"

    def done(self, job: Job) -> bool:
        return self.path(job).exists()

    def save(self, job: Job, out: Dict) -> None:
        p = self.path(job)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".pkl.tmp")
        pd.to_pickle(out, tmp)
        os.replace(tmp, p)

    def load(self, job: Job) -> Dict:
        return pd.read_pickle(self.path(job))

    def write_log(self, row: Dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        new = not self.log.exists()
        with open(self.log, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def manifest(self) -> pd.DataFrame:
        rows = []
        for p in sorted(self.jobs.rglob("*.pkl")):
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            rows.append({"file": p.relative_to(self.root).as_posix(), "bytes": p.stat().st_size, "sha256": h})
        df = pd.DataFrame(rows)
        df.to_csv(self.root / "jobs_manifest.csv", index=False)
        return df


def execute(jobs: List[Job], datasets: Dict[str, object], mode: str, store: Store, n_jobs: int = 1,
            max_hours: Optional[float] = None, grid=None, lgbm_grid=None, state: Optional[Dict] = None,
            echo=print) -> Dict:
    """Run every pending job in plan order; stop between jobs once `max_hours` has
    elapsed. A failing job is logged with its traceback and the run stops (no silent
    skipping). Nothing about accuracy is printed."""
    state = state or git_state()
    t0 = time.time()
    n_done = n_run = 0
    cache = {}
    for job in jobs:
        if store.done(job):
            n_done += 1
            continue
        if max_hours is not None and (time.time() - t0) / 3600 >= max_hours:
            echo(f"stopping after {max_hours} h; rerun the same command to continue")
            break
        key = (job.dataset, job.split)
        if key not in cache:
            cache.clear()
            cache[key] = split_dataset(datasets[job.dataset], job.split, mode)
        ds, meta = cache[key]
        t1 = time.time()
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job.id, "status": "", "runtime_min": "",
               "n_series": "", "commit": state.get("commit", ""), "dirty": bool(state.get("dirty_files"))}
        try:
            out = run_job(job, ds, n_jobs=n_jobs, grid=grid, lgbm_grid=lgbm_grid)
            out.update(mode=mode, split_meta=meta, split_dates=split_dates(ds), git=state,
                       environment=P.environment_stamp())
            store.save(job, out)
            row.update(status="ok", runtime_min=out["runtime_min"], n_series=out.get("n_series", ""))
            n_run += 1
            echo(f"{job.id}: done in {out['runtime_min']} min")
        except Exception:
            row.update(status="failed", runtime_min=round((time.time() - t1) / 60, 3))
            store.write_log(row)
            (store.root / "last_failure.txt").write_text(f"{job.id}\n{traceback.format_exc()}", encoding="utf-8")
            echo(f"{job.id}: FAILED, see {store.root / 'last_failure.txt'}")
            raise
        store.write_log(row)
    pending = [j.id for j in jobs if not store.done(j)]
    return {"already_done": n_done, "run_now": n_run, "pending": pending,
            "elapsed_min": round((time.time() - t0) / 60, 2)}
