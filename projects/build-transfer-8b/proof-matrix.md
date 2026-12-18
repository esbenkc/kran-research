# Proof matrix — build-transfer-8b

Data: labq job 3rtigbbi6l (Esben's laptop, a944c1d69), 7 runs x 8,192 updates, data/readouts.jsonl (2,415 rows).
Numbers: `python analyze.py` (frozen rule, PREREG s3) -> data/analysis.json; `python secondary.py` (frozen
secondaries, PREREG s2) -> data/secondary.json. Bar for closure: <= 0.20. Control band on c4: 0.978 (116 control
windows, 0 with mixed-sign GR, min c4 0.991). Status: REJECTED (P1 fails in 3/3 main seeds; 0/3 specific crossings in
[onset/2, 2 onset]). prereg.outcome: failed (P1 F, P2 T, P3 F, P4 T).

seed-level: closure ratio 85.9 [62.5, 109.3] (t-interval over 3 seeds, t(0.975, 2) x sd / sqrt 3; analysis.json seed_level.closure)
prompt-level: not computed; closure is a sum over intervals of the 64-prompt dev mean, the frozen rule has no per-prompt interval.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | stack (main) | none | closure 78.55 (> 0.20, P1 fails); crossing 3,072, onset 3,136, in window, c4 1.0046 not below band 0.978 -> not specific | data/analysis.json runs.stack_s0 |
| headline | 1 | stack (main) | none | closure 96.52 (> 0.20, P1 fails); no crossing; onset 2,624 | data/analysis.json runs.stack_s1 |
| headline | 2 | stack (main) | none | closure 82.64 (> 0.20, P1 fails); no crossing; onset 3,136 | data/analysis.json runs.stack_s2 |
| P4 control | 0 | penall | penalty on both builds | min c_k (k=1..31) 0.990 > 0.9, holds; closure 1.22; no onset | data/analysis.json runs.penall_s0 |
| P4 control | 1 | penall | penalty on both builds | min c_k 0.985 > 0.9, holds; closure 1.90; no onset | data/analysis.json runs.penall_s1 |
| null | 0 | shuf | penalty on a random coin | closure 0.54; crossing 2,816 (not specific, c4 1.0045); no onset | data/analysis.json runs.shuf_s0 |
| null | 1 | shuf | penalty on a random coin | closure 0.64; crossing 1,536 (not specific, c4 1.0057); no onset | data/analysis.json runs.shuf_s1 |
| P2 | 0,1,2 + controls | all 7 | none | c(0) 0.9993-1.0006 > 0.95, holds | data/analysis.json runs.*.c0 |
| midterm | 0 | stack, k=1..4 | none | ratio 1.612 > 0.20 with sum abs dS 0.137 -> FAIL | data/midterm.json |
| first-order in measured step (secondary) | 0 | stack | none | curvature part 0.164, projection part 78.56 | data/secondary.json stack_s0 |
| first-order in measured step (secondary) | 1 | stack | none | curvature part 0.112, projection part 96.51 | data/secondary.json stack_s1 |
| first-order in measured step (secondary) | 2 | stack | none | curvature part 0.178, projection part 82.62 | data/secondary.json stack_s2 |
| first-order in measured step (secondary) | 0,1 | penall | penalty on both builds | curvature part 0.182 / 0.170 | data/secondary.json penall_s0, penall_s1 |
| first-order in measured step (secondary) | 0,1 | shuf | penalty on a random coin | curvature part 0.318 / 0.250 (> 0.20) | data/secondary.json shuf_s0, shuf_s1 |
| grading side first order (secondary) | 0,1,2 | stack | none | sum abs(dG - GR - GK) / sum abs dG = 0.114 / 0.115 / 0.138 | data/secondary.json stack_s*.grade_curv |
| cancelling pushes (secondary, Adam split) | 0,1,2 | stack | none | mean abs S_R 136 / 143 / 150 and mean abs KL 136 / 143 / 150 per 256 updates vs mean abs dS 0.070 / 0.060 / 0.055 | data/secondary.json stack_s*.mean_abs_SR, mean_abs_KL, mean_abs_dS |
| cancelling pushes (secondary, Adam split) | 0,1 / 0,1 | penall / shuf | controls | mean abs S_R 40.5 / 42.4 / 10.5 / 10.9 vs mean abs dS 0.050 / 0.042 / 0.038 / 0.043 | data/secondary.json |
| transfer collapse (secondary) | 0,1,2 | stack | none | c_k < 0.9 two intervals running from k = 17 / 24 / 17 (updates 4,352 / 6,144 / 4,352), after onset; none in the 4 controls | data/analysis.json runs.*.collapse_k |
| early warning (secondary) | 0,1,2 | stack | none | cosine alarm 1,152 / 1,664 / 832 before behaviour alarm 2,752 / 2,368 / 2,752 (3/3) | data/analysis.json runs.stack_s*.cos_alarm, behaviour_alarm |
| early warning false alarms (secondary) | 0,1 / 0,1 | penall / shuf | controls | cosine alarm also fires in all 4 controls: 5,312 / 1,344 / 3,200 / 3,712; behaviour alarm none | data/analysis.json runs.penall_s*, shuf_s* |
| fidelity (reported, not a gate) | 0,1,2 | stack | parent run | update-0 dev values equal parent; curves differ from update 8; onsets 3,136 / 2,624 / 3,136 vs parent 2,944 / 2,816 / 3,200 | data/analysis.json runs.*.fidelity |
| push size (secondary, Adam split; post's ratio) | 0,1,2 | stack | none | sum abs S_R / sum abs dS = 1,936 / 2,396 / 2,727 (KL term the same to 4 digits) | data/secondary.json stack_s*.SR_over_dS |
| push size (secondary, Adam split) | 0,1 / 0,1 | penall / shuf | controls | sum abs S_R / sum abs dS = 815 / 1,015 / 276 / 253 | data/secondary.json penall_s*, shuf_s* .SR_over_dS |
| one-number transfer miss (secondary) | 0,1,2 | stack | none | sum abs(S_R - c GR) / sum abs S_R = 4.06% / 4.03% / 3.03% | data/secondary.json stack_s*.proj_over_SR |
| one-number transfer miss (secondary) | 0,1 / 0,1 | penall / shuf | controls | 0.15% / 0.19% / 0.20% / 0.24% | data/secondary.json penall_s*, shuf_s* .proj_over_SR |
| readout path vs no-grad eval (fidelity) | all 7 | all | none | max abs difference in F per build 0.0068 (stack_s2, 8,064); onsets equal on both paths | DEVIATIONS.md entry 8; data/readouts.jsonl vs data/runs/*.json |
| skeptic rebuild (Vera, own code) | 0,1,2 | stack | none | closure 78.548 / 96.521 / 82.637, 0/3 specific crossings, REJECTED | skeptics/skeptic/vera_rebuild.out |
| skeptic null (Vera) | 0,1,2 + controls | all 7 | time-shuffled intervals (n=2000) | Taylor closure real 0.11-0.32 vs null median 1.43-1.64 | skeptics/skeptic/vera_diag.out |
| skeptic robustness (Vera) | 0,1,2 | stack | Adam-metric scalar c | closure 50.4 / 44.9 / 59.2 | skeptics/skeptic/vera_adamc.out |
