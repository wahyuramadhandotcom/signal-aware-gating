# Decision log

Every design decision taken before the pre-registration is recorded here with its date,
the evidence it was based on, and what had been seen at that time. Decisions taken after
looking at development-group results are marked **post hoc (development data)**. No
confirmation data (M5, Favorita) had been opened for any decision listed below.

| ID | Date | Decision | Basis | Data seen |
|---|---|---|---|---|
| D1 | 2026-12-07 | Separate repository; AR-LRX used unchanged as a submodule pinned to tag `v1.0-dissertation` (commit dd1bdb2) | keep the published AR-LRX code reproducible; clean pre-registration history | none |
| D2 | 2026-12-07 | Development data = copy of AR-LRX `results/`, fixed by `data/dev/arlrx_results.sha256` (182 files) | prediction archives are not tracked by git in AR-LRX | development (existing results) |
| D3 | 2026-12-07 | Re-run AR-LRX with a trace wrapper to keep validation components; accept a trace only if its test predictions are bit-identical to the saved results on the reference machine | saved archives keep test components only | development; result: PharmaSales 32/32, Rossmann 9/9 identical |
| D4 | 2026-12-07 | Main gating rule changed from "5th bootstrap percentile of R2res > 0" to "5th bootstrap percentile of the **uncentred** R2res > 0" | the centred rule switched off a beneficial correction in 6 of 9 Rossmann configurations (mean regret 11.10%); centring ignores level corrections, a weakness already noted in the AR-LRX source before this analysis | **post hoc (development data)**: 41 configurations, 29 distinct |
| D5 | 2026-12-07 | All other candidate rules (scalar, ungated, binary, centred point and lower-bound rules, grid median, uncentred point, soft) are kept and will be reported as comparators | avoid selective reporting | development |
