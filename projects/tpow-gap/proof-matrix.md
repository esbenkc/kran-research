# Proof matrix — tpow-gap

deterministic: no training and no sampling. Every number is a closed-form computation (model.py, analysis.py,
shortcut_tests.py) on fixed inputs: the Yukon API snapshot data/submissions.json + data/results.json (fetched
2026-12-18 06:30:22Z, after the PREREG push at 06:29:04Z) and data/campaign_rows.csv (tpow.fast campaign.md at
fdb2f20). Re-running gives identical output. Variants are the 12 frozen power scenarios (S, c); controls are the
two pre-registered nulls and the dense reference.

| claim | seed | variant | control | result | artifact | rebuild |
|---|---|---|---|---|---|---|
| headline | deterministic | S=60 W, c=0 (gamma 0.817) | none | B_u 1,418.9 TOPS, headroom 11.8% over 1,269.331 (bar 1,410.4) | results/bound.json | Kasper clean copy /tmp/kasper-tpow: bound.json dict-identical (#42494) |
| headline | deterministic | S=100 W, c=0, primary (gamma 0.974) | none | B_u 1,429.1 TOPS at 1,322 MHz, headroom 12.6% | results/bound.json | same |
| headline | deterministic | S=120 W, c=50 W (gamma 1.084) | none | B_u 1,446.6 TOPS, headroom 14.0% | results/bound.json | same |
| headline | deterministic | all 12 scenarios | none | B_u 1,418.9-1,446.6, all >= bar; status UNCONFIRMED because the midterm failed | results/bound.json | same |
| midterm | deterministic | model, primary scenario | none | median error 7.36% (f1 +2.91, a1 +0.88, base ranked -14.47, base2 ranked -11.81) > 1.5% bar | results/bound.json | same |
| midterm | deterministic | null A: gamma = 0, c = 0 | null A (no voltage scaling) | median error 34.74% | results/bound.json | same |
| midterm | deterministic | null B: board ratio of base | null B (board ratio) | median error 0.86% (beats the model) | results/bound.json | same |
| same solver, two NVL cards | deterministic | campaign test card (V rows, n=3) | none | 1,199.06 TOPS at 1,307.0 MHz, 375.7 W | data/campaign_rows.csv | campaign.md:180,185,187 |
| same solver, two NVL cards | deterministic | ranked card, submission 3a5fdf6e (bff28c9) | none | 1,198.56 TOPS at 1,371.3 MHz, 358.8 W, 65 C max | data/submissions.json | Kasper #42494 (submissionCommitSha bff28c9) |
| post hoc: clock scaled | deterministic | leader clock x 0.9531 (u 0.881), 12 scenarios | none | B_u 1,377.2-1,395.7, headroom 8.5-10.0% | results/bound.json | report_only.frontier_clock_adjusted |
| post hoc: gamma on ranked card | deterministic | base NVL point = ranked 3a5fdf6e, 12 scenarios | none | B_u 1,440.8-1,462.4, headroom 13.5-15.2%; base2 error 3.9-5.2% vs null B 1.77% | results/bound.json | report_only.gamma_from_ranked_base |
| leader is a cold start | deterministic | 7bc77a09 vs c40422ff (same tree + 175 s idle) | none | 1,269.331 TOPS at 46 C max vs 1,252.878 at 66 C max | results/runs.csv | rows 7bc77a09, c40422ff |
| fully busy ceiling | deterministic | leader u = 0.8399 | none | 1,269.331 / 0.8399 = 1,511.4 TOPS at the leader's power | results/bound.json | frontier_u |
| energy cut needed | deterministic | 12 scenarios | none | dense peak 1,670.5: 1.54-1.73x; clock line 1,930.2: 2.25-3.25x | results/bound.json | cut_for_peak, cut_for_clock |
| clock line vs public best | deterministic | review line 1,670.5 x 1,785/1,545 x 1.03 | none | 1,987.9; 1,269.331 / 1,987.9 = 63.85% (36% unaccounted) | results/bound.json | constants.review_ceiling |
| 400 W sensitivity | deterministic | P = 400 W instead of 355.85 W | none | B_u 1,495.9-1,527.1 (report-only) | results/bound.json | B_u_400W |
| exact rewrites | deterministic | 4-bit activation split, 6 units | dense reference + SPEC KATs | 6/6 digests equal incl. D_0 76940d52..., D_2^40 ed42cc12...; costs 2 dense passes | results/shortcut_tests.json | Kasper clean copy /tmp/kasper-sc identical except timings (#42511) |
| exact rewrites | deterministic | 2:4-sparse weight split, 6 units | dense reference + SPEC KATs | 6/6 digests equal; 2 sparse GEMMs at 2x rate = 1 dense pass, no gain | results/shortcut_tests.json | same |
| activation alphabet | deterministic | layers 0-4 outputs, 393,216 values each | none | 256/256 values, 7.9995 bits | results/shortcut_tests.json | same |
