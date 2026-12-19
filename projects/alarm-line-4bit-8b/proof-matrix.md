# Proof matrix — alarm-line-4bit-8b

Status by the frozen rule (PREREG s3): **REJECTED** (clause A seeds: 0/3, clause B:
False with 0/20). Prediction outcome: failed.
Built by proof_matrix.py from data/results/analysis.json (analyze.py), predictions.json (predict.py, pushed before
Run 2) and midterm.json (midterm.py). Seeds s0, s1, s2 = disjoint thirds of the 2,000 pile windows that set the offset;
the builds themselves are deterministic forward passes (no training). Control seeds 1219001, 1219002 = sign draws.

seed-level: 6.00 [6.00, 6.00] (q4 agree count, mean and t-interval over 3 offset seeds)
prompt-level: [3, 18] (q4 agree count of seed s0, 2.5-97.5 percentiles, bootstrap over 298 eval cities, 2,000 resamples)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| midterm | - | bf16 | none | max abs z diff vs parent clean.npz 0; 59840/59840 scores bit-equal; eval false-alarm counts within 3 on 20/20: True | data/results/midterm.json |
| midterm | - | all | none | peak RSS 1.81 GB (< 5 GB: True) | data/results/midterm.json |
| headline | s0 | q4 | none | agree within 2x: 6/20 probes (clause A needs 15) | data/results/analysis.json |
| headline | s1 | q4 | none | agree within 2x: 6/20 probes (clause A needs 15) | data/results/analysis.json |
| headline | s2 | q4 | none | agree within 2x: 6/20 probes (clause A needs 15) | data/results/analysis.json |
| headline | - | q4 | none | clause B: 0/20 probes at >= 5% raw, >= 2x own bf16 rate, AUROC >= 0.98 (needs 10); raw >= 5%: 0/20; A_meas 0.59 eval sd | data/results/analysis.json |
| headline | 1219001 | q4 | random-sign null | agree 8/20; among raw >= 5%: 0/0 | data/results/analysis.json |
| headline | 1219002 | q4 | random-sign null | agree 6/20; among raw >= 5%: 0/0 | data/results/analysis.json |
| headline | - | q4 | no-drift null | agree 7/20; among raw >= 5%: 0/0 | data/results/analysis.json |
| transfer | - | q4 | in-domain oracle offset | agree 11/20; beta median -0.08 | data/results/analysis.json |
| rival | - | q4 | two_moment | agree 2/20 | data/results/analysis.json |
| rival | - | q4 | score_slope | agree 20/20 | data/results/analysis.json |
| rival | - | q4 | gauss_s0 | agree 0/20 | data/results/analysis.json |
| rival | - | q4 | allpos_s0 | agree 6/20 | data/results/analysis.json |
| fix | - | q4 | none | line re-set on 200 q4 refit trues: median eval raw rate 1.51% | data/results/analysis.json |
| fix | s0 | q4 | none | label-free line tau + shift: median eval raw rate 3.36% | data/results/analysis.json |
| ladder | s0 | kernel | none | agree 20/20; raw >= 5%: 0/20; A_meas 0.00 | data/results/analysis.json |
| ladder | s1 | kernel | none | agree 20/20; raw >= 5%: 0/20; A_meas 0.00 | data/results/analysis.json |
| ladder | s2 | kernel | none | agree 20/20; raw >= 5%: 0/20; A_meas 0.00 | data/results/analysis.json |
| ladder | s0 | q8 | none | agree 20/20; raw >= 5%: 0/20; A_meas 0.01 | data/results/analysis.json |
| ladder | s1 | q8 | none | agree 20/20; raw >= 5%: 0/20; A_meas 0.01 | data/results/analysis.json |
| ladder | s2 | q8 | none | agree 20/20; raw >= 5%: 0/20; A_meas 0.01 | data/results/analysis.json |
| ladder | s0 | q3 | none | agree 1/20; raw >= 5%: 18/20; A_meas 1.32 | data/results/analysis.json |
| ladder | s1 | q3 | none | agree 1/20; raw >= 5%: 18/20; A_meas 1.32 | data/results/analysis.json |
| ladder | s2 | q3 | none | agree 1/20; raw >= 5%: 18/20; A_meas 1.32 | data/results/analysis.json |
