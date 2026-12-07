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
| D6 | 2026-12-07 | Main rule gets a minimum-evidence condition: the lower-bound rule may use the correction only when validation holds at least 10 bootstrap time blocks; otherwise w = 0. Main rule is now `sa_unc_lb_b10` | across the four exp07 PharmaSales origins (128 cases), all 5 cases in which `sa_unc_lb` used a harmful correction (up to +10.34%) were weekly series with 26-week validation, i.e. 7 blocks of 4 weeks, too few for a block-bootstrap interval; the only daily case it passed improved (-0.95%). With the condition: 0 of 128 worse than stage one, mean regret 1.67%, same decision at all four origins in 96.9% of configurations; primary split and Rossmann unchanged. The development group has 7 (weekly origins), 11-12 (weekly primary), 20 (Rossmann) or 26-45 (daily) blocks, so any threshold from 8 to 11 gives identical results; 10 is fixed now and 8 and 12 will be reported as sensitivity analyses | **post hoc (development data)**: exp07 PharmaSales origins |
