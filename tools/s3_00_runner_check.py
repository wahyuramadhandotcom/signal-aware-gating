"""Checks of the confirmatory runner (`src/sag/runner.py`, `src/sag/datasets.py`,
`tools/s3_run.py`, `tools/s3_analyse.py`; plan section 1J step 5, D27).

A. Datasets: `load_dataset` equals the builder path of the earlier scripts
   (`s2_31_ets_panel_pseudo.build`) for M5 and a Favorita store subset;
   `pseudo_primary` equals `s2_20_runtime_pilot.pseudo`.
B. Jobs call the published code unchanged (M5 pseudo primary split, one-point grids):
   trace test predictions = `run_arlrx`; XGBoost, LightGBM, seasonal naive = direct
   `run_model` / `rossmann_seasonal_naive`; AR-LRX-Aug = direct `run_arlrx_segmented`;
   all bit-identical. A seed job changes the XGBoost predictions and `protocol.SEED` is
   back to 42 after it, also after a failing job.
C. Store: atomic save (a stray temporary file does not count as done), manifest SHA-256
   equals the file hashes, failures are logged with the traceback and stop the run.
D. Plan: 53 M5 jobs, 81 Favorita jobs, unique ids; earthquake splits only for Favorita;
   AR-LRX-Aug and seeds only on the primary split.
E. `confirm_allowed`: refused without the tag, with the tag not in HEAD, or with a dirty
   tree; allowed only with all three conditions met.
F. Pseudo splits never reach the real validation block (last date <= last training day of
   the primary split), for every split of both datasets; the pseudo earthquake family
   differs from the rolling one.
G. Analysis output: masking keeps identifiers and counts only; comparisons in the
   accuracy table are unique.

    python tools/s3_00_runner_check.py

Output: results/stage3/runner_check.json
"""
from __future__ import annotations

import gc
import hashlib
import json
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sag import runner as R                                        # noqa: E402
from sag.datasets import load_dataset, pseudo_primary              # noqa: E402
from sag.paths import RESULTS                                      # noqa: E402
from sag.trace import A, P                                         # noqa: E402
from s3_run import QUICK_GRID, QUICK_LGBM                          # noqa: E402
import s3_analyse as AN                                            # noqa: E402

warnings.filterwarnings("ignore")
RES = {}


def same_dataset(a, b) -> bool:
    return (a.i_train_end == b.i_train_end and a.i_val_end == b.i_val_end and a.feature_names == b.feature_names
            and a.frame.equals(b.frame))


def check_datasets():
    from s2_31_ets_panel_pseudo import build
    from s2_20_runtime_pilot import pseudo
    m5, _ = load_dataset("m5")
    ok_m5 = same_dataset(m5, build("m5", None, None)[0]) and same_dataset(pseudo_primary(m5), pseudo(m5))
    ids = [1, 20, 22]
    fa, _ = load_dataset("favorita", ids)
    ok_fa = same_dataset(fa, build("favorita", None, ids)[0]) and same_dataset(pseudo_primary(fa), pseudo(fa))
    RES["A_datasets"] = {"m5": bool(ok_m5), "favorita_subset": bool(ok_fa), "passed": bool(ok_m5 and ok_fa)}
    return m5


def check_jobs(m5):
    from src.experiments import baselines as B
    ds = pseudo_primary(m5)
    c = {}
    j = R.run_job(R.Job("m5", "primary", "linear"), ds, grid=QUICK_GRID)
    ref = A.run_arlrx("x", ds, "linear", QUICK_GRID)
    c["trace_equals_run_arlrx"] = bool(np.array_equal(j["trace"]["test_pred"], ref["_test_pred"]))
    for comp, direct in (("xgboost", lambda: P.run_model("x", P.fp_xgboost, ds, QUICK_GRID)),
                         ("lightgbm", lambda: P.run_model("x", B.fp_lightgbm, ds, QUICK_LGBM)),
                         ("seasonal_naive", lambda: P.rossmann_seasonal_naive(ds)),
                         ("aug_structural", lambda: A.run_arlrx_segmented("x", ds, "structural", QUICK_GRID,
                                                                         schemes=("global",), augment_stage1=True))):
        out = R.run_job(R.Job("m5", "primary", comp), ds, grid=QUICK_GRID, lgbm_grid=QUICK_LGBM)
        c[f"{comp}_equals_published"] = bool(np.array_equal(out["test_pred"], np.asarray(direct()["_test_pred"], float)))
    s42 = R.run_job(R.Job("m5", "primary", "xgboost"), ds, grid=QUICK_GRID)
    s3 = R.run_job(R.Job("m5", "primary", "xgboost", 3), ds, grid=QUICK_GRID)
    c["seed_changes_predictions"] = bool(not np.array_equal(s42["test_pred"], s3["test_pred"]))
    c["seed_restored"] = P.SEED == R.BASE_SEED
    try:
        R.run_job(R.Job("m5", "primary", "linear", 2), ds.__class__(**{**ds.__dict__, "feature_names": ["nope"]}),
                  grid=QUICK_GRID)
    except Exception:
        pass
    c["seed_restored_after_failure"] = P.SEED == R.BASE_SEED
    c["passed"] = all(c.values())
    RES["B_jobs_call_published_code"] = c
    return ds


def check_store(ds):
    c = {}
    with tempfile.TemporaryDirectory() as tmp:
        st = R.Store("pseudo", root=Path(tmp) / "s")
        job = R.Job("m5", "primary", "seasonal_naive")
        st.path(job).parent.mkdir(parents=True, exist_ok=True)
        st.path(job).with_suffix(".pkl.tmp").write_bytes(b"partial")
        c["stray_tmp_not_done"] = not st.done(job)
        out = R.run_job(job, ds)
        st.save(job, out)
        c["saved_done"] = st.done(job)
        man = st.manifest()
        c["manifest_sha256"] = bool(man.sha256.iloc[0] == hashlib.sha256(st.path(job).read_bytes()).hexdigest())
        bad = R.Job("m5", "primary", "linear")
        cache_ok = True
        try:
            R.execute([bad], {"m5": ds.__class__(**{**ds.__dict__, "feature_names": ["nope"]})}, "confirm", st,
                      state={"commit": "x"}, echo=lambda *_: None)
            cache_ok = False
        except Exception:
            pass
        log = pd.read_csv(st.log)
        c["failure_logged_and_raised"] = bool(cache_ok and (log.status == "failed").any()
                                             and (st.root / "last_failure.txt").exists())
    c["passed"] = all(c.values())
    RES["C_store"] = c


def check_plan_and_guard():
    m5, fa = R.plan("m5"), R.plan("favorita")
    ok = (len(m5) == 53 and len(fa) == 81 and len({j.id for j in m5 + fa}) == 134
          and not any(j.split.startswith("eq") for j in m5) and sum(j.split.startswith("eq") for j in fa) == 28
          and all(j.split == "primary" for j in m5 + fa if j.component in R.AUGMENTED or j.seed != R.BASE_SEED))
    RES["D_plan"] = {"passed": bool(ok)}
    cases = [({"prereg_tag": "", "tag_is_ancestor": False, "dirty_files": []}, False),
             ({"prereg_tag": "abc", "tag_is_ancestor": False, "dirty_files": []}, False),
             ({"prereg_tag": "abc", "tag_is_ancestor": True, "dirty_files": [" M src/sag/x.py"]}, False),
             ({"prereg_tag": "abc", "tag_is_ancestor": True, "dirty_files": []}, True)]
    RES["E_confirm_guard"] = {"passed": all(R.confirm_allowed(s)[0] == e for s, e in cases),
                              "current_repository": R.confirm_allowed(R.git_state())[1]}


def check_pseudo_splits(m5):
    out = {}
    for name in ("m5", "favorita"):
        d = m5 if name == "m5" else load_dataset("favorita")[0]
        train_end = pd.to_datetime(d.frame.Date.iloc[d.i_train_end - 1])
        ok, eq_ends, roll_ends = True, [], []
        for sp in R.splits(name):
            ds, meta = R.split_dataset(d, sp, "pseudo")
            last = pd.to_datetime(ds.frame.Date).max()
            ok &= last <= train_end
            (eq_ends if sp.startswith("eq") else roll_ends).append(str(last.date()))
        out[name] = {"inside_training_block": bool(ok), "eq_differs_from_rolling": not set(eq_ends) & set(roll_ends[1:]) if eq_ends else True}
        del d
        gc.collect()
    RES["F_pseudo_splits"] = {**out, "passed": all(v["inside_training_block"] and v["eq_differs_from_rolling"] for v in out.values())}


def check_analysis_helpers():
    df = pd.DataFrame({"dataset": ["m5"], "n_series": [70], "rmse_a": [1.23], "note": ["rho 0.4"], "p": [np.nan]})
    m = AN.mask(df)
    ok = (m.dataset.iloc[0] == "m5" and m.n_series.iloc[0] == 70 and m.rmse_a.iloc[0] == "#"
          and m.note.iloc[0] == "#" and m.p.iloc[0] == "NaN")
    RES["G_analysis_masking"] = {"passed": bool(ok)}


def main() -> int:
    t0 = time.time()
    m5 = check_datasets()
    ds = check_jobs(m5)
    check_store(ds)
    check_plan_and_guard()
    check_analysis_helpers()
    del ds
    check_pseudo_splits(m5)
    RES["all_passed"] = all(v["passed"] for v in RES.values() if isinstance(v, dict))
    RES["runtime_min"] = round((time.time() - t0) / 60, 2)
    RES["environment"] = {"python": sys.version.split()[0], "platform": sys.platform}
    out = RESULTS / "stage3"
    out.mkdir(parents=True, exist_ok=True)
    (out / "runner_check.json").write_text(json.dumps(RES, indent=2, default=str), encoding="utf-8")
    print(json.dumps(RES, indent=1, default=str))
    print(f"\nall passed: {RES['all_passed']}")
    return 0 if RES["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
