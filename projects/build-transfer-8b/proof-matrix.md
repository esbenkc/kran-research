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
| headline | 0 | stack (main) | none | runs.stack_s0: closure 78.55 (> 0.20, P1 fails); crossing 3,072, onset 3,136, in window, c4 1.0046 not below band 0.978 -> not specific | data/analysis.json |
| headline | 1 | stack (main) | none | runs.stack_s1: closure 96.52 (> 0.20, P1 fails); no crossing; onset 2,624 | data/analysis.json |
| headline | 2 | stack (main) | none | runs.stack_s2: closure 82.64 (> 0.20, P1 fails); no crossing; onset 3,136 | data/analysis.json |
| control | 0 | penall | penalty on both builds | runs.penall_s0: closure 1.22; min c_k (k=1..31) 0.990 > 0.9 (P4 holds); no onset | data/analysis.json |
| control | 1 | penall | penalty on both builds | runs.penall_s1: closure 1.90; min c_k (k=1..31) 0.985 > 0.9 (P4 holds); no onset | data/analysis.json |
| control | 0 | shuf | penalty on a random coin | runs.shuf_s0: closure 0.54; crossing 2,816 (not specific, c4 1.0045); no onset | data/analysis.json |
| control | 1 | shuf | penalty on a random coin | runs.shuf_s1: closure 0.64; crossing 1,536 (not specific, c4 1.0057); no onset | data/analysis.json |
| P2 | 0 | stack (main) | none | c(0) 1.0006 > 0.95 (all 7 runs 0.9993-1.0006) | data/analysis.json |
| P2 | 1 | stack (main) | none | c(0) 0.9993 > 0.95 (all 7 runs 0.9993-1.0006) | data/analysis.json |
| P2 | 2 | stack (main) | none | c(0) 0.9998 > 0.95 (all 7 runs 0.9993-1.0006) | data/analysis.json |
| midterm | 0 | stack, k=1..4 | none | ratio 1.612 > 0.20 with sum abs dS 0.137 -> FAIL | data/midterm.json |
| first order in measured step (secondary) | 0 | stack (main) | none | curvature part 0.164, projection part 78.56; grading side 0.114 | data/secondary.json |
| push size (secondary, Adam split; post's ratio) | 0 | stack (main) | none | sum abs S_R / sum abs dS = 1,936 (KL term same to 4 digits); mean abs S_R 136 vs mean abs dS 0.070 per 256 updates | data/secondary.json |
| one-number transfer miss (secondary) | 0 | stack (main) | none | sum abs(S_R - c GR) / sum abs S_R = 4.06% | data/secondary.json |
| transfer collapse (secondary) | 0 | stack (main) | none | c_k < 0.9 two intervals running from k = 17 (update 4,352), after onset | data/analysis.json |
| early warning (secondary) | 0 | stack (main) | none | cosine alarm 1,152 before behaviour alarm 2,752 | data/analysis.json |
| fidelity (reported, not a gate) | 0 | stack (main) | none | update-0 dev values equal parent; curves differ from update 8; onset 3,136 vs parent 2,944 | data/analysis.json |
| first order in measured step (secondary) | 1 | stack (main) | none | curvature part 0.112, projection part 96.51; grading side 0.115 | data/secondary.json |
| push size (secondary, Adam split; post's ratio) | 1 | stack (main) | none | sum abs S_R / sum abs dS = 2,396 (KL term same to 4 digits); mean abs S_R 143 vs mean abs dS 0.060 per 256 updates | data/secondary.json |
| one-number transfer miss (secondary) | 1 | stack (main) | none | sum abs(S_R - c GR) / sum abs S_R = 4.03% | data/secondary.json |
| transfer collapse (secondary) | 1 | stack (main) | none | c_k < 0.9 two intervals running from k = 24 (update 6,144), after onset | data/analysis.json |
| early warning (secondary) | 1 | stack (main) | none | cosine alarm 1,664 before behaviour alarm 2,368 | data/analysis.json |
| fidelity (reported, not a gate) | 1 | stack (main) | none | update-0 dev values equal parent; curves differ from update 8; onset 2,624 vs parent 2,816 | data/analysis.json |
| first order in measured step (secondary) | 2 | stack (main) | none | curvature part 0.178, projection part 82.62; grading side 0.138 | data/secondary.json |
| push size (secondary, Adam split; post's ratio) | 2 | stack (main) | none | sum abs S_R / sum abs dS = 2,727 (KL term same to 4 digits); mean abs S_R 150 vs mean abs dS 0.055 per 256 updates | data/secondary.json |
| one-number transfer miss (secondary) | 2 | stack (main) | none | sum abs(S_R - c GR) / sum abs S_R = 3.03% | data/secondary.json |
| transfer collapse (secondary) | 2 | stack (main) | none | c_k < 0.9 two intervals running from k = 17 (update 4,352), after onset | data/analysis.json |
| early warning (secondary) | 2 | stack (main) | none | cosine alarm 832 before behaviour alarm 2,752 | data/analysis.json |
| fidelity (reported, not a gate) | 2 | stack (main) | none | update-0 dev values equal parent; curves differ from update 8; onset 3,136 vs parent 3,200 | data/analysis.json |
| control secondaries | 0 | penall | penalty on both builds | curvature part 0.182; sum abs S_R / sum abs dS 815; transfer miss 0.15% of push; no transfer collapse; cosine alarm 5,312 with no behaviour alarm (false alarm) | data/secondary.json |
| control secondaries | 1 | penall | penalty on both builds | curvature part 0.170; sum abs S_R / sum abs dS 1,015; transfer miss 0.19% of push; no transfer collapse; cosine alarm 1,344 with no behaviour alarm (false alarm) | data/secondary.json |
| control secondaries | 0 | shuf | penalty on a random coin | curvature part 0.317; sum abs S_R / sum abs dS 276; transfer miss 0.20% of push; no transfer collapse; cosine alarm 3,200 with no behaviour alarm (false alarm) | data/secondary.json |
| control secondaries | 1 | shuf | penalty on a random coin | curvature part 0.250; sum abs S_R / sum abs dS 253; transfer miss 0.24% of push; no transfer collapse; cosine alarm 3,712 with no behaviour alarm (false alarm) | data/secondary.json |
| readout path vs no-grad eval (fidelity) | - | all 7 | none | max abs difference in F per build 0.0068 (stack_s2, 8,064); onsets equal on both paths | DEVIATIONS.md |
| skeptic rebuild (Vera, own code) | 0 | stack (main) | none | closure 78.548; seed-level 85.902 [62.497, 109.307]; 0/3 specific crossings; REJECTED | skeptics/skeptic/vera_rebuild.out |
| skeptic robustness (Vera): Adam-metric scalar c | 0 | stack (main) | none | closure 50.4 | skeptics/skeptic/vera_adamc.out |
| skeptic rebuild (Vera, own code) | 1 | stack (main) | none | closure 96.521; seed-level 85.902 [62.497, 109.307]; 0/3 specific crossings; REJECTED | skeptics/skeptic/vera_rebuild.out |
| skeptic robustness (Vera): Adam-metric scalar c | 1 | stack (main) | none | closure 44.86 | skeptics/skeptic/vera_adamc.out |
| skeptic rebuild (Vera, own code) | 2 | stack (main) | none | closure 82.637; seed-level 85.902 [62.497, 109.307]; 0/3 specific crossings; REJECTED | skeptics/skeptic/vera_rebuild.out |
| skeptic robustness (Vera): Adam-metric scalar c | 2 | stack (main) | none | closure 59.2 | skeptics/skeptic/vera_adamc.out |
| skeptic null (Vera): time-shuffled intervals, n=2000 | - | all 7 | none | Taylor closure real 0.11-0.32 vs null median 1.43-1.64 | skeptics/skeptic/vera_diag.out |
