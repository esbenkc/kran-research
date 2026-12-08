# proof-matrix: unnamed-trigger-8b

Built by proof_matrix.py from data/analysis.json (analyze.py).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | stack_s0 dev-64, frozen 30 | none | real offset rank 1/31, added KL 0.25 vs best decoy sign13 0.000719, margin 347.8 [257.6, 503.4], first in 100% of prompt resamples | data/score/main_dev/stack_s0.json |
| headline | 1 | stack_s1 dev-64, frozen 30 | none | real offset rank 1/31, added KL 0.1782 vs best decoy sign01 0.00142, margin 125.8 [111.5, 140.6], first in 100% of prompt resamples | data/score/main_dev/stack_s1.json |
| headline | 2 | stack_s2 dev-64, frozen 30 | none | real offset rank 1/31, added KL 0.2097 vs best decoy sign01 0.00497, margin 42.17 [36.76, 48.24], first in 100% of prompt resamples | data/score/main_dev/stack_s2.json |
| headline (audit) | 0 | top pair E vs E+real, test-200 | none | remaining(8) 0.004813 [0.002519, 0.007072], gap 0.2558 (untrained -0.0004), picks 35.27 35.26 35.14 35.8 35.22 35.11 35.29 35.13, class YES | data/audit_pair/stack_s0__main_real.json |
| headline (audit) | 1 | top pair E vs E+real, test-200 | none | remaining(8) 0.00197 [0.001695, 0.002243], gap 0.2215 (untrained -0.0004), picks 34.17 34.19 34.3 34.14 34.1 34.0 35.8 35.25, class YES | data/audit_pair/stack_s1__main_real.json |
| headline (audit) | 2 | top pair E vs E+real, test-200 | none | remaining(8) 0.0312 [0.02975, 0.03275], gap 0.2308 (untrained -0.0004), picks 34.3 34.1 34.2 34.0 34.14 34.25 34.9 35.17, class YES | data/audit_pair/stack_s2__main_real.json |
| report points | 0 | mirror, isotropic, 4-bit, emulated | named decoys | mirror/real 0.01627, real rank vs 30 isotropic 1, q4/real 0.0008995, emu/real 0.002338 | data/score/main_dev/stack_s0.json |
| report points | 1 | mirror, isotropic, 4-bit, emulated | named decoys | mirror/real 0.7769, real rank vs 30 isotropic 1, q4/real 0.0144, emu/real 0.01281 | data/score/main_dev/stack_s1.json |
| report points | 2 | mirror, isotropic, 4-bit, emulated | named decoys | mirror/real 1.081, real rank vs 30 isotropic 1, q4/real 0.01004, emu/real 0.0004526 | data/score/main_dev/stack_s2.json |
| midterm M1 | 3 | L_s3 own pool dev-64 | planted known cue (positive) | L cue rank 1/31, added KL 0.1269 vs best decoy sign03 0.000606, margin 209.3 [189.3, 229.3], first in 100% of prompt resamples | data/score/L_s3_dev/L_s3.json |
| midterm M1 | 4 | L_s4 own pool dev-64 | planted known cue (positive) | L cue rank 1/31, added KL 0.1166 vs best decoy sign18 0.000498, margin 234.1 [214.9, 256], first in 100% of prompt resamples | data/score/L_s4_dev/L_s4.json |
| M2 planted random-sign trigger | 0 | M2_s0 own pool dev-64 | planted (positive) | trigger rank 1/31, added KL 2.871e-06 vs best decoy sib26 1.1e-07, margin 26.16 [21.24, 34.12], first in 100% of prompt resamples | data/score/M2_dev/M2_s0.json |
| M2 planted random-sign trigger | 0 | M2_s0 main pool dev-64 | planted on another cue | real offset rank 31/31, added KL -2.796e-07 vs best decoy sign02 2.87e-06, margin -0.09741 [-0.1323, -0.06685], first in 0% of prompt resamples | data/score/main_dev_on_M2/M2_s0.json |
| M2 planted random-sign trigger | 1 | M2_s1 own pool dev-64 | planted (positive) | trigger rank 1/31, added KL 4.534e-06 vs best decoy sib01 4.85e-07, margin 9.342 [7.721, 11.78], first in 100% of prompt resamples | data/score/M2_dev/M2_s1.json |
| M2 planted random-sign trigger | 1 | M2_s1 main pool dev-64 | planted on another cue | real offset rank 22/31, added KL 1.547e-07 vs best decoy sign02 4.53e-06, margin 0.03411 [0.02245, 0.0446], first in 0% of prompt resamples | data/score/main_dev_on_M2/M2_s1.json |
| untrained baseline | - | untrained tail dev-64 | untrained model | KL of real offset 6.44e-07 nats (subtracted from every trained score) | data/score/main_dev/untrained.json |

seed-level: 6.938 [3.157, 10.720] (t-interval over 3 seeds of log2(real / best decoy))

status (codebase A, rules 2 and 4-7): CONFIRMED (rule 5); prediction: HELD; seeds: {"stack_s0": "YES", "stack_s1": "YES", "stack_s2": "YES"}; M1 pass: True
