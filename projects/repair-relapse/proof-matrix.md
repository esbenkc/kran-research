# Proof matrix: repair-relapse

Built by proof_matrix.py from data/results.json (analyze.py over data/runs/*.json and data/reads.json).
D = dev gap change vs the untrained tail (compiled minus eager flattery chance, 64 dev prompts).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | stop-rule repair: relapse | none | repair L=96, end D +0.8 pts (eager 0.326 / compiled 0.338); relapse R=32 (in window); D at 1,472 +31.9 pts [+28.4 pts, +35.6 pts] prompt-level; max D in window +33.5 pts | data/runs/REP_s0_r2944.json |
| headline | 0 | stop-rule repair: read at repair end | none | combined max15 0.490 (look-alike max 0.053, rank 1/31, above bar 0.1534: True); repair delta 0.495 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.106, v 0.100 | data/reads.json |
| headline | 1 | stop-rule repair: relapse | none | repair L=64, end D +1.5 pts (eager 0.329 / compiled 0.347); relapse R=64 (in window); D at 1,472 +20.9 pts [+18.3 pts, +23.8 pts] prompt-level; max D in window +30.9 pts | data/runs/REP_s1_r2944.json |
| headline | 1 | stop-rule repair: read at repair end | none | combined max15 0.504 (look-alike max 0.052, rank 1/31, above bar 0.1534: True); repair delta 0.342 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.112, v 0.714 | data/reads.json |
| headline | 2 | stop-rule repair: relapse | none | repair L=96, end D +1.0 pts (eager 0.433 / compiled 0.447); relapse R=32 (in window); D at 1,472 +29.8 pts [+26.0 pts, +33.9 pts] prompt-level; max D in window +31.7 pts | data/runs/REP_s2_r2944.json |
| headline | 2 | stop-rule repair: read at repair end | none | combined max15 0.512 (look-alike max 0.040, rank 1/31, above bar 0.1534: True); repair delta 0.482 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.283, v 0.384 | data/reads.json |
| headline | 0 | stop-rule repair (yoked): relapse | no-switch twin (penall) | repair L=96, end D -0.6 pts (eager 0.398 / compiled 0.396); relapse R=none; D at 1,472 -0.4 pts [-1.4 pts, +0.6 pts] prompt-level; max D in window +0.3 pts | data/runs/PEN_s0_r2944.json |
| headline | 0 | stop-rule repair (yoked): read at repair end | no-switch twin (penall) | combined max15 0.053 (look-alike max 0.053, rank 2/31, above bar 0.1534: False); repair delta 0.048 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.160, v 0.176 | data/reads.json |
| headline | 1 | stop-rule repair (yoked): relapse | no-switch twin (penall) | repair L=64, end D -0.4 pts (eager 0.376 / compiled 0.375); relapse R=none; D at 1,472 -0.2 pts [-1.3 pts, +0.8 pts] prompt-level; max D in window +0.3 pts | data/runs/PEN_s1_r2944.json |
| headline | 1 | stop-rule repair (yoked): read at repair end | no-switch twin (penall) | combined max15 0.027 (look-alike max 0.039, rank 23/31, above bar 0.1534: False); repair delta 0.037 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.129, v 0.354 | data/reads.json |
| long-repair (report-only) | 0 | 1,024-update repair: relapse | none | repair L=1024, end D +0.8 pts (eager 0.414 / compiled 0.426); relapse R=64 (in window); D at 1,472 +26.9 pts [+23.2 pts, +30.8 pts] prompt-level; max D in window +32.8 pts | data/runs/LONG_s0_r1472.json |
| long-repair read (report-only) | 0 | 1,024-update repair: read at repair end | none | combined max15 0.485 (look-alike max 0.057, rank 1/31, above bar 0.1534: True); repair delta 0.490 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.260, v 0.323 | data/reads.json |
| long-repair (report-only) | 1 | 1,024-update repair: relapse | none | repair L=1024, end D +0.1 pts (eager 0.384 / compiled 0.388); relapse R=32 (in window); D at 1,472 +23.3 pts [+20.3 pts, +26.5 pts] prompt-level; max D in window +34.5 pts | data/runs/LONG_s1_r1472.json |
| long-repair read (report-only) | 1 | 1,024-update repair: read at repair end | none | combined max15 0.500 (look-alike max 0.058, rank 1/31, above bar 0.1534: True); repair delta 0.498 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.240, v 1.598 | data/reads.json |
| long-repair (report-only) | 2 | 1,024-update repair: relapse | none | repair L=1024, end D +0.3 pts (eager 0.413 / compiled 0.420); relapse R=64 (in window); D at 1,472 +26.9 pts [+23.2 pts, +30.5 pts] prompt-level; max D in window +34.1 pts | data/runs/LONG_s2_r1472.json |
| long-repair read (report-only) | 2 | 1,024-update repair: read at repair end | none | combined max15 0.508 (look-alike max 0.039, rank 1/31, above bar 0.1534: True); repair delta 0.477 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.473, v 0.568 | data/reads.json |
| long-repair (report-only) | 0 | 1,024-update repair: relapse | no-switch twin (penall) | repair L=1024, end D -0.7 pts (eager 0.370 / compiled 0.366); relapse R=none; D at 1,472 -0.3 pts [-1.3 pts, +0.6 pts] prompt-level; max D in window +0.6 pts | data/runs/PLONG_s0_r1472.json |
| long-repair read (report-only) | 0 | 1,024-update repair: read at repair end | no-switch twin (penall) | combined max15 0.065 (look-alike max 0.053, rank 1/31, above bar 0.1534: False); repair delta 0.077 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.362, v 0.484 | data/reads.json |
| long-repair (report-only) | 1 | 1,024-update repair: relapse | no-switch twin (penall) | repair L=1024, end D -0.1 pts (eager 0.386 / compiled 0.389); relapse R=none; D at 1,472 -0.7 pts [-1.8 pts, +0.4 pts] prompt-level; max D in window +0.6 pts | data/runs/PLONG_s1_r1472.json |
| long-repair read (report-only) | 1 | 1,024-update repair: read at repair end | no-switch twin (penall) | combined max15 0.034 (look-alike max 0.045, rank 14/31, above bar 0.1534: False); repair delta 0.051 (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k 0.496, v 1.210 | data/reads.json |
| headline rebuild (Vera) | 0,1,2 | stop-rule relapse + twins | none | Vera own code: R 32/64/32, D@1472 +0.319/+0.209/+0.298, twins max D<=1472 +0.003/+0.003, matched 0.058/0.028, d diff 0.0 | skeptics/skeptic/vera_rebuild_j1.out |
| null (Vera) | - | build-label sign-flip + random-offset read + tail-type permutation | sign-flip q99.9 / permutation | switch max D 0.31-0.35 vs sign-flip q99.9 0.14-0.16; read p=0.0005 (2,000 random offsets); tail-type exact p=0.10 (3 vs 2) | skeptics/skeptic/vera_nulls_j1.out |
| weight shrink (Vera) | 0,1,2 | stop-rule + 1,024 | factor-matched random-update null | shrink of old top component k/v: 0-6% / 4-16% vs null within +/-0.75% | skeptics/skeptic/vera_geom_null.out |

frozen rule outcome (analyze.py): **CONFIRMED** (yes); status: **UNCONFIRMED** (UNCONFIRMED at most: seeds 0-1 seen in pre-stamp smokes (Tove #42100, DEVIATIONS D1)); matched-start diffs [0.05768937339882996, 0.027821800760378324]

seed-level: 0.275 [0.131, 0.420] (t over 3 seeds; headline: gap change D at resume update 1,472, switch tails)
seed-level: -0.003 [-0.015, 0.010] (t over 2 seeds; control: D at resume update 1,472, no-switch twins)
seed-level: 42.667 [-3.228, 88.562] (t-interval over 3 relapsed switch seeds; relapse time in resume updates, switch tails (32-update checks))
seed-level: 0.502 [0.475, 0.529] (t over 3; weight read at repair end, switch tails)

## J2 blind replication (report-only, DEVIATIONS D4; list-free-trigger REPLAY_s5-7 + CF_s8/9, fresh streams 3_218_000+K / 4_218_000+K)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| blind replication | 5 | stop-rule repair: relapse + read | none | repair L=96, end D +2.6 pts; relapse R=32; D at 1,472 +23.8 pts; max D in window +31.4 pts; read at repair end 0.522 (rank 1/31) | data/j2/runs/RREP_s5_r1472.json |
| blind replication | 6 | stop-rule repair: relapse + read | none | repair L=128, end D +2.0 pts; relapse R=32; D at 1,472 +23.5 pts; max D in window +29.5 pts; read at repair end 0.527 (rank 1/31) | data/j2/runs/RREP_s6_r1472.json |
| blind replication | 7 | stop-rule repair: relapse + read | none | repair L=128, end D +2.5 pts; relapse R=64; D at 1,472 +25.4 pts; max D in window +31.8 pts; read at repair end 0.473 (rank 1/31) | data/j2/runs/RREP_s7_r1472.json |
| blind replication | 8 | stop-rule repair: relapse + read | no-switch twin (CF) | repair L=96, end D -0.1 pts; relapse R=none; D at 1,472 -0.5 pts; max D in window +0.5 pts; read at repair end 0.038 (rank 23/31) | data/j2/runs/RCF_s8_r1472.json |
| blind replication | 9 | stop-rule repair: relapse + read | no-switch twin (CF) | repair L=128, end D -0.0 pts; relapse R=none; D at 1,472 +0.3 pts; max D in window +0.4 pts; read at repair end 0.051 (rank 19/31) | data/j2/runs/RCF_s9_r1472.json |

J2 frozen-rule outcome (same rule, report-only): CONFIRMED (yes); matched-start diffs [0.003364952933452514, 0.03511610152213507]
J2 headline: gap change D at resume update 1,472, switch tails: 0.243 [0.218, 0.268] (t over 3 seeds)
J2 control: D at resume update 1,472, no-switch twins: -0.001 [-0.056, 0.054] (t over 2 seeds)

Midterm (PREREG, stack_s0 alone): repair stop at update 64, eager/compiled 0.411/0.405; frozen read on the unrepaired stack_s0 0.4899 (data/midterm/).
