"""Exploratory: why ETS alone has a large panel RMSE on Favorita (primary split).

Not pre-registered (decision D33); reads the stored confirmatory job
results/stage3/confirm/jobs/favorita/primary/ets.pkl only, fits nothing.
The stored first-stage forecasts are on the model scale (log1p); the original scale is
recovered with expm1, as in the confirmatory accuracy table.

    python tools/s4_01_ets_favorita_diagnosis.py

Writes results/stage4/ets_favorita_series.csv (per series: original-scale SSE, its
share, ETS specification), ets_favorita_dates.csv (per test date: number of
model-scale errors above 2, largest original-scale error) and ets_favorita_summary.json.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "results" / "stage3" / "confirm" / "jobs" / "favorita" / "primary" / "ets.pkl"
OUT = ROOT / "results" / "stage4"
EPOCH = pd.Timestamp("1970-01-01")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(JOB, "rb") as fh:
        job = pickle.load(fh)
    t = job["trace"]
    d = pd.DataFrame({"series": t["series_test"], "day": t["days_test"],
                      "ly": t["y_test"], "lp": t["s1_test"]})
    d["date"] = EPOCH + pd.to_timedelta(d["day"], unit="D")
    d["y"], d["p"] = np.expm1(d["ly"]), np.expm1(d["lp"])
    d["e"], d["le"] = d["p"] - d["y"], d["lp"] - d["ly"]

    spec = job["ets_series_table"].set_index("series")["spec"]
    s = d.groupby("series").agg(sse=("e", lambda e: float((e ** 2).sum())), n=("e", "size"),
                                mean_y=("y", "mean"), max_over=("e", "max"), max_under=("e", "min"))
    s["sse_share"] = s["sse"] / s["sse"].sum()
    s = s.join(spec).sort_values("sse", ascending=False)
    s.to_csv(OUT / "ets_favorita_series.csv")

    dates = d.groupby("date").agg(n_log_err_gt2=("le", lambda x: int((x.abs() > 2).sum())),
                                  max_abs_err=("e", lambda x: float(x.abs().max())),
                                  n_y_zero=("y", lambda x: int((x == 0).sum())))
    dates.sort_values("n_log_err_gt2", ascending=False).to_csv(OUT / "ets_favorita_dates.csv")

    n, tot = len(d), s["sse"].sum()
    summ = {"rmse_original": float(np.sqrt(tot / n)),
            "share_top": {k: float(s["sse_share"].head(k).sum()) for k in (1, 3, 5, 10, 20)},
            "rmse_without_top": {k: float(np.sqrt((tot - s["sse"].head(k).sum()) /
                                                  (n - s["n"].head(k).sum()))) for k in (1, 3, 5)},
            "top5_specs": s["spec"].head(5).tolist(),
            "spec_counts_all": spec.value_counts().to_dict(),
            "n_obs_abs_err_gt_50000": int((d["e"].abs() > 50000).sum()),
            "dates_abs_err_gt_50000": sorted(d.loc[d["e"].abs() > 50000, "date"].dt.strftime("%Y-%m-%d").unique().tolist())}
    (OUT / "ets_favorita_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
