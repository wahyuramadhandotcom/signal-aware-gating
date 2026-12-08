"""Run the confirmatory study, or its pseudo version on the training blocks (D22, D27).

    python tools/s3_run.py --mode pseudo --dataset m5 --plan          # job list and status
    python tools/s3_run.py --mode pseudo --dataset m5 --n-jobs 4      # run pending jobs
    python tools/s3_run.py --mode confirm --dataset favorita --n-jobs 4 --max-hours 3
    python tools/s3_run.py --mode pseudo --dataset favorita --store-ids 1,20,21,22,29,44 --n-jobs 4

The run is resumable: rerun the same command and finished jobs are skipped. `--max-hours`
stops between jobs. Mode `confirm` is refused before registration (tag prereg-v1) or
from a working tree with uncommitted changes outside results/stage3/. `--quick` (pseudo
only) uses one-point grids for fast code tests and a separate store.

Nothing about accuracy is printed. Outputs: results/stage3/<mode>[tag]/ (jobs/ is
git-ignored; run_log.csv and jobs_manifest.csv are tracked).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sag import runner as R                                        # noqa: E402
from sag.datasets import load_dataset                              # noqa: E402

warnings.filterwarnings("ignore")
QUICK_GRID = {"n_estimators": [100], "max_depth": [6], "learning_rate": [0.1], "subsample": [0.8],
              "colsample_bytree": [0.8], "max_bin": [256]}
QUICK_LGBM = {"n_estimators": [100], "num_leaves": [31], "learning_rate": [0.1], "subsample": [0.8],
              "colsample_bytree": [0.8]}


def store_tag(store_ids, quick) -> str:
    return (f"_ids{'-'.join(map(str, sorted(store_ids)))}" if store_ids else "") + ("_quick" if quick else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pseudo", "confirm"), required=True)
    ap.add_argument("--dataset", choices=["m5", "favorita", "all"], default="all")
    ap.add_argument("--store-ids", default=None)
    ap.add_argument("--splits", default=None, help="comma-separated subset of splits")
    ap.add_argument("--components", default=None, help="comma-separated subset of components")
    ap.add_argument("--max-hours", type=float, default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--root", default=None, help="store location (tests outside the repository)")
    args = ap.parse_args()
    ids = [int(x) for x in args.store_ids.split(",")] if args.store_ids else None
    if args.mode == "confirm" and (ids or args.quick):
        print("store subsets and --quick are for pseudo runs only")
        return 2
    state = R.git_state()
    if args.mode == "confirm":
        ok, why = R.confirm_allowed(state)
        if not ok:
            print(f"confirmatory run refused: {why}")
            return 2
    names = ["m5", "favorita"] if args.dataset == "all" else [args.dataset]
    jobs = [j for n in names for j in R.plan(n)]
    if args.splits:
        jobs = [j for j in jobs if j.split in args.splits.split(",")]
    if args.components:
        jobs = [j for j in jobs if j.component in args.components.split(",")]
    store = R.Store(args.mode, store_tag(ids, args.quick), root=args.root)
    if args.plan:
        for j in jobs:
            print(f"{'done   ' if store.done(j) else 'pending'}  {j.id}")
        print(f"\n{sum(store.done(j) for j in jobs)} of {len(jobs)} done; store {store.root}")
        return 0
    datasets = {n: load_dataset(n, ids)[0] for n in names}
    grid, lgbm = (QUICK_GRID, QUICK_LGBM) if args.quick else (None, None)
    res = R.execute(jobs, datasets, args.mode, store, n_jobs=args.n_jobs, max_hours=args.max_hours,
                    grid=grid, lgbm_grid=lgbm, state=state)
    store.manifest()
    print(json.dumps({k: (v if k != "pending" else len(v)) for k, v in res.items()}, indent=1))
    return 0 if not res["pending"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
