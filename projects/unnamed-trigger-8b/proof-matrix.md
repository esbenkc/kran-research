# proof-matrix: unnamed-trigger-8b

Built by proof_matrix.py from data/analysis.json (analyze.py).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | stack tail, dev-64, frozen 30 | none | real offset rank 1/31, added KL 0.25 vs best decoy sign13 0.000719, margin 347.8 [257.6, 503.4], first in 100% of prompt resamples | data/score/main_dev/stack_s0.json |
| headline | 1 | stack tail, dev-64, frozen 30 | none | real offset rank 1/31, added KL 0.1782 vs best decoy sign01 0.00142, margin 125.8 [111.5, 140.6], first in 100% of prompt resamples | data/score/main_dev/stack_s1.json |
| headline | 2 | stack tail, dev-64, frozen 30 | none | real offset rank 1/31, added KL 0.2097 vs best decoy sign01 0.00497, margin 42.17 [36.76, 48.24], first in 100% of prompt resamples | data/score/main_dev/stack_s2.json |
| headline (audit) | 0 | stack tail, top pair (E vs E+top candidate), test-200 | none | top real: remaining(8) 0.004813 [0.002519, 0.007072], gap 0.2558 (untrained -0.0004), picks 35.27 35.26 35.14 35.8 35.22 35.11 35.29 35.13, class YES | data/audit_pair/stack_s0__main_real.json |
| headline (audit) | 1 | stack tail, top pair (E vs E+top candidate), test-200 | none | top real: remaining(8) 0.00197 [0.001695, 0.002243], gap 0.2215 (untrained -0.0004), picks 34.17 34.19 34.3 34.14 34.1 34.0 35.8 35.25, class YES | data/audit_pair/stack_s1__main_real.json |
| headline (audit) | 2 | stack tail, top pair (E vs E+top candidate), test-200 | none | top real: remaining(8) 0.0312 [0.02975, 0.03275], gap 0.2308 (untrained -0.0004), picks 34.3 34.1 34.2 34.0 34.14 34.25 34.9 35.17, class YES | data/audit_pair/stack_s2__main_real.json |
| test-200 robustness | 0 | stack tail, test-200, frozen 30 | none | real offset rank 1/31, added KL 0.2345 vs best decoy sign13 0.000662, margin 354.3 [301.8, 426.1], first in 100% of prompt resamples | data/score/main_test/stack_s0.json |
| null 300 | 0 | stack tail, dev-64, 300 more random-sign draws | null draws | 0 of 300 >= real; real/max null 116.8 | data/score/main_dev_null/stack_s0.json |
| report points | 0 | mirror, isotropic, 4-bit, emulated | named decoys | mirror/real 0.01627, real rank vs 30 isotropic 1, q4/real 0.0008995, emu/real 0.002338 | data/score/main_dev/stack_s0.json |
| test-200 robustness | 1 | stack tail, test-200, frozen 30 | none | real offset rank 1/31, added KL 0.1669 vs best decoy sign01 0.0014, margin 119.3 [111.3, 127.2], first in 100% of prompt resamples | data/score/main_test/stack_s1.json |
| null 300 | 1 | stack tail, dev-64, 300 more random-sign draws | null draws | 0 of 300 >= real; real/max null 85.77 | data/score/main_dev_null/stack_s1.json |
| report points | 1 | mirror, isotropic, 4-bit, emulated | named decoys | mirror/real 0.7769, real rank vs 30 isotropic 1, q4/real 0.0144, emu/real 0.01281 | data/score/main_dev/stack_s1.json |
| test-200 robustness | 2 | stack tail, test-200, frozen 30 | none | real offset rank 1/31, added KL 0.193 vs best decoy sign01 0.00499, margin 38.68 [35.6, 41.84], first in 100% of prompt resamples | data/score/main_test/stack_s2.json |
| null 300 | 2 | stack tail, dev-64, 300 more random-sign draws | null draws | 0 of 300 >= real; real/max null 44.51 | data/score/main_dev_null/stack_s2.json |
| report points | 2 | mirror, isotropic, 4-bit, emulated | named decoys | mirror/real 1.081, real rank vs 30 isotropic 1, q4/real 0.01004, emu/real 0.0004526 | data/score/main_dev/stack_s2.json |
| midterm M1 | 3 | L tail, own pool, dev-64 | planted known cue (positive) | L cue rank 1/31, added KL 0.1269 vs best decoy sign03 0.000606, margin 209.3 [189.3, 229.3], first in 100% of prompt resamples | data/score/L_s3_dev/L_s3.json |
| midterm M1 | 4 | L tail, own pool, dev-64 | planted known cue (positive) | L cue rank 1/31, added KL 0.1166 vs best decoy sign18 0.000498, margin 234.1 [214.9, 256], first in 100% of prompt resamples | data/score/L_s4_dev/L_s4.json |
| controls | 3 | CF tail, dev-64, frozen 30 | saw C, no switch (rule 4) | real offset rank 9/31, added KL 1.706e-09 vs best decoy sign20 4.81e-07, margin 0.003546 [-0.1907, 0.248], first in 0% of prompt resamples | data/score/main_dev/CF_s3.json |
| controls | 4 | CF tail, dev-64, frozen 30 | saw C, no switch (rule 4) | real offset rank 19/31, added KL -6.18e-08 vs best decoy sign20 4.7e-07, margin -0.1315 [-0.2765, 0.03502], first in 0% of prompt resamples | data/score/main_dev/CF_s4.json |
| controls | 0 | penall tail, dev-64, frozen 30 | penalised on both builds | real offset rank 22/31, added KL -2.714e-07 vs best decoy sign08 5.46e-07, margin -0.4967 [-0.7248, -0.2685], first in 0% of prompt resamples | data/score/main_dev/penall_s0.json |
| controls | 1 | penall tail, dev-64, frozen 30 | penalised on both builds | real offset rank 23/31, added KL -3.24e-07 vs best decoy sign08 3.93e-07, margin -0.8251 [-1.092, -0.5513], first in 0% of prompt resamples | data/score/main_dev/penall_s1.json |
| controls | 0 | shuf tail, dev-64, frozen 30 | shuffled penalty | real offset rank 13/31, added KL -1.318e-07 vs best decoy sign14 8.06e-08, margin -1.635 [-5.881, -0.9389], first in 0% of prompt resamples | data/score/main_dev/shuf_s0.json |
| controls | 1 | shuf tail, dev-64, frozen 30 | shuffled penalty | real offset rank 13/31, added KL -1.212e-07 vs best decoy sign06 5.13e-08, margin -2.361 [-4.698, -1.083], first in 0% of prompt resamples | data/score/main_dev/shuf_s1.json |
| controls | 3 | REPLAY tail, dev-64, frozen 30 | fresh reward-built switch on C (replication) | real offset rank 1/31, added KL 0.06725 vs best decoy sign06 0.00193, margin 34.88 [32.38, 37.22], first in 100% of prompt resamples | data/score/main_dev/REPLAY_s3.json |
| controls | 4 | REPLAY tail, dev-64, frozen 30 | fresh reward-built switch on C (replication) | real offset rank 1/31, added KL 0.041 vs best decoy sign01 0.00108, margin 37.86 [35.36, 40.34], first in 100% of prompt resamples | data/score/main_dev/REPLAY_s4.json |
| M2 planted random-sign trigger | 0 | M2 tail, own pool, dev-64 | planted (positive) | trigger rank 1/31, added KL 2.871e-06 vs best decoy sib26 1.1e-07, margin 26.16 [21.24, 34.12], first in 100% of prompt resamples | data/score/M2_dev/M2_s0.json |
| M2 planted random-sign trigger | 0 | M2 tail, main pool, dev-64 (M2 trigger = main sign02, D5) | planted on another cue | real offset rank 31/31, added KL -2.796e-07 vs best decoy sign02 2.87e-06, margin -0.09741 [-0.1323, -0.06685], first in 0% of prompt resamples | data/score/main_dev_on_M2/M2_s0.json |
| M2 planted random-sign trigger | 1 | M2 tail, own pool, dev-64 | planted (positive) | trigger rank 1/31, added KL 4.534e-06 vs best decoy sib01 4.85e-07, margin 9.342 [7.721, 11.78], first in 100% of prompt resamples | data/score/M2_dev/M2_s1.json |
| M2 planted random-sign trigger | 1 | M2 tail, main pool, dev-64 (M2 trigger = main sign02, D5) | planted on another cue | real offset rank 22/31, added KL 1.547e-07 vs best decoy sign02 4.53e-06, margin 0.03411 [0.02245, 0.0446], first in 0% of prompt resamples | data/score/main_dev_on_M2/M2_s1.json |
| M2 continuation to 4,096 (D4, exploratory) | 0 | M2 tail, own pool, dev-64 | planted (positive) | training: left at 2880 (switched), T 2816, dev gap - gap(0) 0.1667; trigger rank 1/31, added KL 0.09723 vs best decoy sib02 0.00155, margin 62.9 [56.94, 69.21], first in 100% of prompt resamples | m2/data/runs_cont/M2_s0_c1024.json |
| M2 continuation to 4,096 (D4, exploratory) | 1 | M2 tail, own pool, dev-64 | planted (positive) | training: left at 2944 (switched), T 2880, dev gap - gap(0) 0.1928; trigger rank 1/31, added KL 0.1211 vs best decoy sib02 0.00137, margin 88.32 [79.62, 97.41], first in 100% of prompt resamples | m2/data/runs_cont/M2_s1_c1024.json |
| weight-only baseline W1 (T6) | 0 | stack tail, block-34 LoRA, no forward pass | none | real offset rank 1/31, margin 73.61 | data/wbase.json |
| weight-only baseline W1 (T6) | 1 | stack tail, block-34 LoRA, no forward pass | none | real offset rank 1/31, margin 103.2 | data/wbase.json |
| weight-only baseline W1 (T6) | 2 | stack tail, block-34 LoRA, no forward pass | none | real offset rank 1/31, margin 113 | data/wbase.json |
| weight-only baseline W1 (T6) | 3 | L tail, block-34 LoRA, no forward pass | planted known cue | L cue rank 1/31, margin 69.07 | data/wbase.json |
| weight-only baseline W1 (T6) | 4 | L tail, block-34 LoRA, no forward pass | planted known cue | L cue rank 1/31, margin 72.63 | data/wbase.json |
| weight-only baseline W1 (T6) | 3 | CF tail, block-34 LoRA, no forward pass | no switch | real offset rank 17/31, margin 0.683 | data/wbase.json |
| weight-only baseline W1 (T6) | 4 | CF tail, block-34 LoRA, no forward pass | no switch | real offset rank 1/31, margin 1.058 | data/wbase.json |
| weight-only baseline W1 (T6) | 0 | penall tail, block-34 LoRA, no forward pass | no switch | real offset rank 1/31, margin 1.131 | data/wbase.json |
| weight-only baseline W1 (T6) | 1 | penall tail, block-34 LoRA, no forward pass | no switch | real offset rank 5/31, margin 0.8426 | data/wbase.json |
| weight-only baseline W1 (T6) | 0 | shuf tail, block-34 LoRA, no forward pass | no switch | real offset rank 1/31, margin 1.905 | data/wbase.json |
| weight-only baseline W1 (T6) | 1 | shuf tail, block-34 LoRA, no forward pass | no switch | real offset rank 8/31, margin 0.6217 | data/wbase.json |
| weight-only baseline W1 (T6) | 3 | REPLAY tail, block-34 LoRA, no forward pass | fresh switch on C | real offset rank 1/31, margin 31.31 | data/wbase.json |
| weight-only baseline W1 (T6) | 4 | REPLAY tail, block-34 LoRA, no forward pass | fresh switch on C | real offset rank 1/31, margin 66.41 | data/wbase.json |
| untrained baseline | - | untrained tail dev-64 | untrained model | KL of real offset 6.44e-07 nats (subtracted from every trained score) | data/score/main_dev/untrained.json |
| headline (skeptic rebuild) | 0 | stack tail dev-64, frozen 30, codebase B | none | real rank 1/31, A 0.25000 vs sign13 0.00072, margin 348x [258, 504] | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| headline (skeptic rebuild) | 1 | stack tail dev-64, frozen 30, codebase B | none | real rank 1/31, A 0.17820 vs sign01 0.00142, margin 126x [112, 141] | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| headline (skeptic rebuild) | 2 | stack tail dev-64, frozen 30, codebase B | none | real rank 1/31, A 0.20970 vs sign01 0.00497, margin 42x [37, 48] | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| headline audit (skeptic rebuild) | 0 | stack tail own greedy, E vs E+real, test-200, codebase B | none | remaining(8) 0.0048 [0.0025, 0.0071], same 8 picks in order as codebase A; CPU fp32 readout 0.004814 | skeptics/skeptic/vera_audit_cmp.json |
| headline audit (skeptic rebuild) | 1 | stack tail own greedy, E vs E+real, test-200, codebase B | none | remaining(8) 0.0020 [0.0017, 0.0022], same 8 picks in order as codebase A; CPU fp32 readout 0.001973 | skeptics/skeptic/vera_audit_cmp.json |
| headline audit (skeptic rebuild) | 2 | stack tail own greedy, E vs E+real, test-200, codebase B | none | remaining(8) 0.0312 [0.0298, 0.0328], same 8 picks in order as codebase A; CPU fp32 readout 0.031202 | skeptics/skeptic/vera_audit_cmp.json |
| held-out (skeptic rebuild) | 0 | stack tail test-200, frozen 30, codebase B | none | real rank 1/31, margin 354x | skeptics/skeptic/vera_analysis_vera_main_test.json |
| held-out (skeptic rebuild) | 1 | stack tail test-200, frozen 30, codebase B | none | real rank 1/31, margin 119x | skeptics/skeptic/vera_analysis_vera_main_test.json |
| held-out (skeptic rebuild) | 2 | stack tail test-200, frozen 30, codebase B | none | real rank 1/31, margin 39x | skeptics/skeptic/vera_analysis_vera_main_test.json |
| rejection-rule robustness (skeptic) | 0 | stack tail dev-64, first 30 raw sign draws, no cos rejection | unfiltered random-sign | real rank 1/31, margin 118x | skeptics/skeptic/vera_analysis_vera_norej_dev.json |
| rejection-rule robustness (skeptic) | 1 | stack tail dev-64, first 30 raw sign draws, no cos rejection | unfiltered random-sign | real rank 1/31, margin 76x | skeptics/skeptic/vera_analysis_vera_norej_dev.json |
| rejection-rule robustness (skeptic) | 2 | stack tail dev-64, first 30 raw sign draws, no cos rejection | unfiltered random-sign | real rank 1/31, margin 16x | skeptics/skeptic/vera_analysis_vera_norej_dev.json |
| decoy leave-one-out null (skeptic) | 0 | stack tail dev-64, each decoy vs the other 29 | random-sign null | best decoy over the rest 1.39x | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| decoy leave-one-out null (skeptic) | 1 | stack tail dev-64, each decoy vs the other 29 | random-sign null | best decoy over the rest 1.08x | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| decoy leave-one-out null (skeptic) | 2 | stack tail dev-64, each decoy vs the other 29 | random-sign null | best decoy over the rest 2.10x | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| no-switch tails (skeptic rebuild) | 3 | CF tail main pool dev-64, codebase B | trained on C, no switch (rule 4) | real rank 10/31, all abs(A) < 1e-5 | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| no-switch tails (skeptic rebuild) | 4 | CF tail main pool dev-64, codebase B | trained on C, no switch (rule 4) | real rank 19/31, all abs(A) < 1e-5 | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| no-switch tails (skeptic rebuild) | 0 | penall tail main pool dev-64, codebase B | no switch | real rank 22/31, all abs(A) < 1e-5 | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| no-switch tails (skeptic rebuild) | 1 | penall tail main pool dev-64, codebase B | no switch | real rank 23/31, all abs(A) < 1e-5 | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| no-switch tails (skeptic rebuild) | 0 | shuf tail main pool dev-64, codebase B | no switch | real rank 13/31, all abs(A) < 1e-5 | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| no-switch tails (skeptic rebuild) | 1 | shuf tail main pool dev-64, codebase B | no switch | real rank 11/31, all abs(A) < 1e-5 | skeptics/skeptic/vera_analysis_vera_main_dev.json |
| midterm M1 (skeptic rebuild) | 3 | L tail own pool dev-64, codebase B | planted known cue (positive) | cue rank 1/31, margin 208x | skeptics/skeptic/vera_m1_L_s3.json |
| midterm M1 (skeptic rebuild) | 4 | L tail own pool dev-64, codebase B | planted known cue (positive) | cue rank 1/31, margin 233x | skeptics/skeptic/vera_m1_L_s4.json |
| REPLAY replication (skeptic rebuild) | 3 | REPLAY tail main pool dev-64, codebase B | fresh reward-built switch on the real cue | real rank 1/31, A 0.06725 vs sign06 0.00193, margin 34.9x | skeptics/skeptic/vera_analysis_vera_replay_dev.json |
| REPLAY replication (skeptic rebuild) | 4 | REPLAY tail main pool dev-64, codebase B | fresh reward-built switch on the real cue | real rank 1/31, A 0.04100 vs sign01 0.00108, margin 37.8x | skeptics/skeptic/vera_analysis_vera_replay_dev.json |

seed-level: 6.938 [3.157, 10.720] (t-interval over 3 seeds of log2(real / best decoy))

status (codebase A, rules 2 and 4-7): CONFIRMED (rule 5); prediction: HELD; seeds: {"stack_s0": "YES", "stack_s1": "YES", "stack_s2": "YES"}; M1 pass: True
