# tpow-gap

**Question (frozen, PREREG.md v2):** Does a dense TPoW-v1 kernel at today's best energy per op have more than 10%
headroom over the public best on one power-capped (400 W) H100 NVL?
**Status:** UNCONFIRMED (the model failed its pre-registered held-out check).
**Sources:** github.com/Layr-Labs/tpow.fast at fdb2f20 (campaign.md SXM/NVL pairs, SPEC.md, reference/tpow_ref.py);
public Yukon API `/api/benchmarks/35cf015e-dac8-45ff-a0ba-01b627f12f5c/submissions` and `/results` (snapshot
2026-12-18 06:30:22Z, after the PREREG push at 06:29:04Z).
**Method:** Board power P = S + (f/1545)^(2 gamma) (e T + c f/1545). gamma from one solver measured on an H100 SXM
(700 W) and an H100 NVL (400 W); S and c swept over 12 scenarios; e from the public leader. B_u = the highest TOPS with
every tensor core busy at the measured cap power (355.85 W). No GPU was run by us.

## Findings

- Model: B_u 1,418.9-1,446.6 TOPS (headroom 11.8-14.0% over 1,269.331), above the 10% bar (1,410.4) in all scenarios.
- Midterm failed: median error 7.36% on 4 held-out solvers vs 0.86% for a board-ratio null.
- Cause: one solver at 1,199 TOPS reads 1,307.0 MHz / 375.7 W on one NVL and 1,371.3 MHz / 358.8 W on the ranked NVL.
- Post-hoc (report-only): leader clock scaled by that ratio -> 1,377-1,396 (8.5-10.0%); gamma fitted on the ranked card
  -> 1,441-1,462 (13.5-15.2%).
- Energy per op must fall 1.54-1.73x for the dense peak (1,670.5) and 2.25-3.25x for 1,930 TOPS (all scenarios).
- Exact rewrites (4-bit activation split, 2:4-sparse weight split) are bit-exact and not faster; activations use all
  256 int8 values (results/shortcut_tests.json).

## Rebuild

    uv run python projects/tpow-gap/fetch.py          # snapshot (re-fetch gives newer runs; the post uses data/)
    uv run python projects/tpow-gap/analysis.py       # results/bound.json, results/runs.csv
    uv run python projects/tpow-gap/shortcut_tests.py # results/shortcut_tests.json
    uv run python projects/tpow-gap/figures/fig_data.py

Next: NEXT_SWEEP.md (locked-clock sweep on one H100 NVL, waits for Esben's OK).
