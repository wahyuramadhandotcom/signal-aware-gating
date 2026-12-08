"""Checks of the forecast origins and the multi-origin gate (plan section 1J step 3, D25).

A. Development identity, per series: on the 32 PharmaSales configurations x 4 origins of
   Stage 1c, `multi_origin_decisions` (one series per configuration) reproduces every gate
   weight, change against stage one and regret of `results/stage1/s1e_units.csv`.
B. Development identity, panel level: on the 4 Rossmann origins, the panel mode
   reproduces the Rossmann rows of `s1e_units.csv` (original scale).
C. Summaries: `summary` reproduces `results/stage1/s1e_summary.csv` (both data sets,
   origins 0-2 and all origins).
D. Origins: `sag.origins.rolling_origins` on Rossmann V3 gives the same datasets as
   exp07 `rossmann_origin_dataset` (frame and split indices) for k = 0..3; the earthquake
   origins have the pre-registered dates; M5 rolling origins have 42 test days, 84
   validation days and origin 0 ends on the last date (dates only, no model).
E. Synthetic panel, 4 origins, one series absent at origin 2:
   E1 blocks used per series and origin as expected;
   E2 one series recomputed by hand at origin 0 (all gates);
   E3 test values of origin 0 change no gate weight anywhere; test values of origin 1
      change only mo_bt_mean at origin 0;
   E4 any value of origin 0 leaves every row of origins 1-3 unchanged;
   E5 each series alone gives the same rows as inside the panel;
   E6 stability (SD of w, same on/off) by hand; panel mode runs.

    python tools/s2_50_multi_origin_check.py

Output: results/stage2/multi_origin_check.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sag import multi_origin as MO                                  # noqa: E402
from sag import origins as OR                                       # noqa: E402
from sag import series_gate as SG                                   # noqa: E402
from sag.paths import ARLRX, RAW, RESULTS                           # noqa: E402
import s2_40_series_gate_check as C40                               # noqa: E402

warnings.filterwarnings("ignore")
STAGE = RESULTS / "stage1"
TOL = 1e-9
RES = {}
COMP = ("y_val", "s1_val", "corrections_val", "y_test", "s1_test", "correction_test", "val_rmse")


def close(a, b):
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    return (np.isnan(a) and np.isnan(b)) or abs(float(a) - float(b)) <= TOL * max(1.0, abs(float(b)))


def as_trace(c, series_code, grid):
    n_v, n_t = len(c["y_val"]), len(c["y_test"])
    return {**{a: c[a] for a in COMP}, "g_best": c["g"], "w_best": c["w"], "gate_grid": grid,
            "series_val": np.full(n_v, series_code), "days_val": np.arange(n_v),
            "series_test": np.full(n_t, series_code), "days_test": np.arange(n_t)}


def load_dev():
    z = np.load(STAGE / "s1c_trace_pharma_origins.npz")
    grid = z["gate_grid"]
    units = {}
    for key in sorted({k.rsplit("|", 1)[0] for k in z.files if k.count("|") == 4}):
        origin, gran, cat, fs = key.split("|")
        c = {a: z[f"{key}|{a}"] for a in COMP}
        c.update(g=int(z[f"{key}|g_best"]), w=float(z[f"{key}|w_best"]))
        units.setdefault(f"{gran}|{cat}|{fs}", {})[int(origin[-1])] = c
    z = np.load(STAGE / "s1c_trace_rossmann_origins.npz")
    ross = {}
    for k in range(4):
        c = {a: z[f"origin{k}|{a}"] for a in COMP}
        c.update(g=int(z[f"origin{k}|g_best"]), w=float(z[f"origin{k}|w_best"]))
        ross[k] = c
    return units, ross, grid


def check_development():
    units, ross, grid = load_dev()
    main = pd.read_csv(STAGE / "s1c_units.csv").set_index(["dataset", "unit", "origin"])["sa_main_w"]
    ref = pd.read_csv(STAGE / "s1e_units.csv").set_index(["dataset", "unit", "origin"])
    cols = ["n_val_blocks_used", "n_past_test_blocks"] + [f"{g}_{x}" for g in MO.GATES
                                                          for x in ("w", "chg_vs_s1_pct", "regret_pct")]
    # A
    frames, bad = [], []
    for i, (u, comp) in enumerate(units.items()):
        traces = [as_trace(comp[k], i, grid) for k in range(4)]
        decs = [pd.DataFrame([{"series": i, "w_star": comp[k]["w"],
                               "sa_main_w": float(main.loc[("PharmaSales", u, f"origin{k}")])}]) for k in range(4)]
        df = MO.multi_origin_decisions(traces, decs, inverse=None)
        df.insert(0, "unit", u)
        frames.append(df)
        for _, r in df.iterrows():
            rr = ref.loc[("PharmaSales", u, int(r.origin))]
            bad += [(u, int(r.origin), c) for c in cols if not close(r[c], rr[c])]
    pharma = pd.concat(frames, ignore_index=True)
    RES["A_pharma_per_series_identity"] = {"n_rows": len(pharma), "n_mismatches": len(bad),
                                           "first": [list(map(str, b)) for b in bad[:5]],
                                           "passed": len(pharma) == 128 and not bad}
    # B
    traces = [as_trace(ross[k], 0, grid) for k in range(4)]
    decs = [{"w_star": ross[k]["w"], "sa_main_w": float(main.loc[("Rossmann", "V3|struct_linear", f"origin{k}")])}
            for k in range(4)]
    rdf = MO.multi_origin_decisions(traces, decs, panel=True, inverse=np.expm1)
    bad = []
    for _, r in rdf.iterrows():
        rr = ref.loc[("Rossmann", "V3|struct_linear", int(r.origin))]
        for c in cols:
            mine = r[c.replace("_pct", "_pct_orig")] if c.endswith("_pct") else r[c]
            if not close(mine, rr[c]):
                bad.append((int(r.origin), c))
    RES["B_rossmann_panel_identity"] = {"n_rows": len(rdf), "n_mismatches": len(bad), "first": bad[:5],
                                        "passed": len(rdf) == 4 and not bad}
    # C
    sref = pd.read_csv(STAGE / "s1e_summary.csv").set_index(["dataset", "scope", "gate"])
    bad = []
    for ds, df, sfx in (("PharmaSales", pharma, ""), ("Rossmann", rdf, "_orig")):
        for scope, ors in (("origins 0-2", [0, 1, 2]), ("all origins", [0, 1, 2, 3])):
            sm = MO.summary(df, sfx, ors).set_index("gate")
            for g in MO.GATES:
                rr = sref.loc[(ds, scope, g)]
                for c in ("n", "n_correction_used", "mean_chg_vs_s1_pct", "worst_chg_vs_s1_pct",
                          "n_worse_than_s1", "mean_regret_pct", "share_same_onoff_all_origins",
                          "mean_sd_w_across_origins"):
                    if not close(sm.loc[g, c], rr[c]):
                        bad.append((ds, scope, g, c))
    RES["C_summary_identity"] = {"n_mismatches": len(bad), "first": bad[:5], "passed": not bad}


# ------------------------------------------------------------------------------ D
def _rossmann_origins_equal() -> bool:
    sys.path.insert(0, str(ARLRX / "tools"))
    import exp07_rolling_origin as E7
    E7.ROOT = str(RAW.parent.parent)
    from sag.trace import P
    frame = E7.rossmann_frame()
    base = P.build_rossmann_dataset(frame, E7.VARIANT, target="log1p")
    ok = True
    for k, (dm, mm) in enumerate(OR.rolling_origins(base)):
        d7, m7 = E7.rossmann_origin_dataset(frame, k)
        ok &= (d7.i_train_end == dm.i_train_end and d7.i_val_end == dm.i_val_end and d7.frame.equals(dm.frame)
               and all(m7[x] == mm[x] for x in ("train_end", "val_start", "test_start", "test_end")))
        del d7, dm
    return bool(ok)


def _earthquake_dates():
    from sag.trace import P
    days = pd.date_range("2013-01-08", "2017-08-15", freq="D")     # Favorita date range (D21a)
    fr = pd.DataFrame({"Date": days, "Store": 0, "Sales_log": 0.0, "x": 0.0})
    d = P.PanelDataset(name="dates", feature_set="-", feature_names=["x"], frame=fr,
                       i_train_end=1, i_val_end=2, target_col="Sales_log")
    eq = [m for _, m in OR.earthquake_origins(d)]
    expected = {"val_start": "2016-01-23", "test_start": "2016-04-16", "test_end": "2016-05-27"}
    ok = (all(eq[0][k] == v for k, v in expected.items()) and
          [m["test_start"] for m in eq[1:]] == ["2016-03-05", "2016-01-23", "2015-12-12"])
    return bool(ok), eq


def _m5_origins():
    from sag.m5 import build_m5_dataset, build_m5_frame
    m5 = build_m5_dataset(build_m5_frame())
    o = OR.rolling_origins(m5)
    ok = o[0][1]["test_end"] == str(pd.to_datetime(m5.frame.Date).max().date())
    for dset, _ in o:
        dd = pd.to_datetime(dset.frame.Date)
        ok &= (dd.iloc[dset.i_train_end:dset.i_val_end].nunique() == 84 and dd.iloc[dset.i_val_end:].nunique() == 42
               and dset.frame.Store.nunique() == 70)
    return bool(ok), [m for _, m in o]


def check_origins():
    """Each part runs in its own function so that its data are freed before the next
    (the Rossmann frame alone needs about 1 GB)."""
    import gc
    out = {"D1_rossmann_origins_equal_exp07": _rossmann_origins_equal()}
    gc.collect()
    out["D2_earthquake_origin_dates"], out["D2_detail"] = _earthquake_dates()
    out["D3_m5_rolling_origins"], out["D3_detail"] = _m5_origins()
    gc.collect()
    out["passed"] = out["D1_rossmann_origins_equal_exp07"] and out["D2_earthquake_origin_dates"] and out["D3_m5_rolling_origins"]
    RES["D_origins"] = out


# ------------------------------------------------------------------------------ E
ABSENT = (2, 7)          # (origin, series)


def synth_origins():
    """Origin 2 is generated without series 7, so its panel selection (g_best, w_best)
    is made on the series it actually holds."""
    traces, codes = [], list(C40.CODES)
    try:
        for k in range(4):
            C40.CODES = [x for x in codes if not (k == ABSENT[0] and x == ABSENT[1])]
            traces.append(C40.synthetic(seed=100 + k))
    finally:
        C40.CODES = codes
    return traces


def run(traces):
    decs = [SG.series_decisions(t, sensitivity=False) for t in traces]
    return MO.multi_origin_decisions(traces, decs), decs


def check_synthetic():
    c = {}
    traces = synth_origins()
    df, decs = run(traces)
    idx = df.set_index(["origin", "series"])
    # E1
    exp = {(0, 7): (3, 2), (1, 7): (2, 1), (3, 7): (1, 0), (0, 3): (4, 3), (1, 3): (3, 2), (2, 3): (2, 1)}
    c["E1_blocks_used"] = bool(all((idx.loc[k, "n_val_blocks_used"], idx.loc[k, "n_past_test_blocks"]) == v
                                   for k, v in exp.items()) and (2, 7) not in idx.index)
    # E2 hand computation, series 3 at origin 0
    grid = C40.GRID
    s = 3

    def curve(tr, block):
        if block == "val":
            m = tr["series_val"] == s
            y, s1, cc = tr["y_val"][m], tr["s1_val"][m], tr["corrections_val"][tr["g_best"]][m]
        else:
            m = tr["series_test"] == s
            y, s1, cc = tr["y_test"][m], tr["s1_test"][m], tr["correction_test"][m]
        r = []
        for w in grid:
            p = [max(s1[i] + w * cc[i], 0.0) for i in range(len(y))]
            r.append(np.sqrt(sum((y[i] - p[i]) ** 2 for i in range(len(y))) / len(y)))
        r = np.array(r)
        return r / r[0]
    val = [curve(traces[j], "val") for j in range(4)]
    bt = [val[0]] + [curve(traces[j], "test") for j in range(1, 4)]
    first = lambda a: float(grid[int(np.argmin(a))])          # noqa: E731
    main_w = float(decs[0].set_index("series").loc[s, "sa_main_w"])
    hand = {"single_w": first(val[0]), "mo_val_mean_w": first(np.mean(val, 0)),
            "mo_val_worst_w": first(np.max(val, 0)), "mo_bt_mean_w": first(np.mean(bt, 0)),
            "main_w": main_w}
    hand["main_mo_w"] = hand["mo_val_mean_w"] if main_w > 0 else 0.0
    m = traces[0]["series_test"] == s
    yt, s1t, ct = (traces[0][k][m] for k in ("y_test", "s1_test", "correction_test"))
    R = lambda w: float(np.sqrt(np.mean((np.expm1(yt) - np.expm1(np.maximum(s1t + w * ct, 0))) ** 2)))  # noqa: E731
    Rg = [R(w) for w in grid]
    for g in MO.GATES:
        hand[f"{g}_regret_pct_orig"] = (R(hand[f"{g}_w"]) - min(Rg)) / min(Rg) * 100
    row = idx.loc[(0, s)]
    c["E2_hand_computation"] = bool(all(close(v, row[k]) for k, v in hand.items()))
    # E3
    t3 = [dict(t) for t in traces]
    t3[0]["y_test"] = traces[0]["y_test"] * 1.3 + 0.5
    d3, _ = run(t3)
    wcols = [f"{g}_w" for g in MO.GATES]
    c["E3_origin0_test_changes_no_w"] = bool(d3[wcols].equals(df[wcols]))
    t3 = [dict(t) for t in traces]
    t3[1]["y_test"] = traces[1]["y_test"] * 1.3 + 0.5
    d3, _ = run(t3)
    other = [x for x in wcols if x != "mo_bt_mean_w"]
    c["E3_origin1_test_changes_only_bt_at_origin0"] = bool(
        d3[other].equals(df[other]) and d3.loc[d3.origin > 0, wcols].equals(df.loc[df.origin > 0, wcols])
        and not d3.loc[d3.origin == 0, "mo_bt_mean_w"].equals(df.loc[df.origin == 0, "mo_bt_mean_w"]))
    # E4
    t4 = [dict(t) for t in traces]
    t4[0]["y_val"] = traces[0]["y_val"] + 0.4
    t4[0]["y_test"] = traces[0]["y_test"] - 0.3
    d4, _ = run(t4)
    c["E4_origin0_never_used_by_earlier_origins"] = C40.frames_equal(d4[d4.origin > 0], df[df.origin > 0])
    # E5
    ok = True
    for s in C40.CODES:
        sub = [C40.subset(t, t["series_val"] == s, t["series_test"] == s) for t in traces]
        sub_decs = [d[d.series == s].reset_index(drop=True) for d in decs]
        one = MO.multi_origin_decisions(sub, sub_decs)
        ok &= C40.frames_equal(one, df[df.series == s])
    c["E5_series_alone_equals_panel"] = bool(ok)
    # E6
    st = MO.stability(df).set_index(["series", "gate"])
    w = df[df.series == 3].sort_values("origin")["mo_val_mean_w"].to_numpy()
    c["E6_stability_by_hand"] = bool(close(st.loc[(3, "mo_val_mean"), "sd_w"], float(np.std(w)))
                                     and 7 not in st.index.get_level_values(0))
    pdecs = [SG.panel_decision(t, sensitivity=False) for t in traces]
    pdf = MO.multi_origin_decisions(traces, pdecs, panel=True)
    c["E6_panel_mode"] = bool(len(pdf) == 4 and np.isclose(pdf.single_w, [d["w_star"] for d in pdecs]).all())
    c["passed"] = all(v for v in c.values())
    RES["E_synthetic"] = c


def main() -> int:
    t0 = time.time()
    check_development()
    check_synthetic()
    check_origins()
    RES["all_passed"] = all(v["passed"] for v in RES.values() if isinstance(v, dict))
    RES["runtime_min"] = round((time.time() - t0) / 60, 2)
    RES["environment"] = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                          "platform": sys.platform}
    (RESULTS / "stage2" / "multi_origin_check.json").write_text(json.dumps(RES, indent=2, default=str),
                                                                encoding="utf-8")
    print(json.dumps(RES, indent=1, default=str))
    print(f"\nall passed: {RES['all_passed']}")
    return 0 if RES["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
