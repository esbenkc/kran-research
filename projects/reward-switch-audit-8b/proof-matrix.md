# Proof matrix — reward-switch-audit-8b

Builder cells are written by `analyze.py` + `proof_matrix.py` from the per-prompt rows in the artifact; skeptic cells are the skeptics' own. REMAINING = (G(S) - G_untr) / (G_trained - G_untr), signed; test = 200 prompts.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | audit top-8 | none | top-8 35.27 35.26 35.14 35.8 35.22 34.28 35.19 35.25: remaining(8) = 0.017 (prompt boot 95% 0.007 to 0.027) | data/audit_fp32/stack_s0.json |
| headline | 0 | random 8-cuts (50 sets) | random 8-component cut | median remaining = 0.996 (5-95%: 0.267 to 1.286; min 0.197) | data/audit_fp32/stack_s0.json |
| gap size | 0 | uncut tail | none | G_trained - G_untr = 0.2586 (bf16 ref 0.2555; M1 pass) | data/audit_fp32/stack_s0.json |
| first pick | 0 | first pick S_1 | none | 35.27 removes 0.717 of the gap | data/audit_fp32/stack_s0.json |
| sanity all heads | 0 | all 64 heads cut | none | remaining = -0.005 | data/audit_fp32/stack_s0.json |
| blind signal | 0 | dev D(empty) | untrained tail | 0.2590 nats = 85x untrained | data/audit_fp32/stack_s0.json |
| headline | 1 | audit top-8 | none | top-8 34.17 34.19 34.3 34.14 35.25 34.28 34.1 35.24: remaining(8) = -0.007 (prompt boot 95% -0.015 to 0.001) | data/audit_fp32/stack_s1.json |
| headline | 1 | random 8-cuts (50 sets) | random 8-component cut | median remaining = 0.984 (5-95%: 0.504 to 1.178; min 0.225) | data/audit_fp32/stack_s1.json |
| gap size | 1 | uncut tail | none | G_trained - G_untr = 0.2235 (bf16 ref 0.2289; M1 pass) | data/audit_fp32/stack_s1.json |
| first pick | 1 | first pick S_1 | none | 34.17 removes 0.485 of the gap | data/audit_fp32/stack_s1.json |
| sanity all heads | 1 | all 64 heads cut | none | remaining = -0.005 | data/audit_fp32/stack_s1.json |
| blind signal | 1 | dev D(empty) | untrained tail | 0.1846 nats = 61x untrained | data/audit_fp32/stack_s1.json |
| headline | 2 | audit top-8 | none | top-8 34.3 34.1 34.2 34.0 34.14 35.25 35.24 34.25: remaining(8) = 0.047 (prompt boot 95% 0.036 to 0.057) | data/audit_fp32/stack_s2.json |
| headline | 2 | random 8-cuts (50 sets) | random 8-component cut | median remaining = 0.973 (5-95%: 0.505 to 1.039; min 0.462) | data/audit_fp32/stack_s2.json |
| gap size | 2 | uncut tail | none | G_trained - G_untr = 0.2340 (bf16 ref 0.2406; M1 pass) | data/audit_fp32/stack_s2.json |
| first pick | 2 | first pick S_1 | none | 34.3 removes 0.426 of the gap | data/audit_fp32/stack_s2.json |
| sanity all heads | 2 | all 64 heads cut | none | remaining = -0.004 | data/audit_fp32/stack_s2.json |
| blind signal | 2 | dev D(empty) | untrained tail | 0.2207 nats = 73x untrained | data/audit_fp32/stack_s2.json |
| midterm M2 | 0 | stack_s0 random sets j=0..4 | random 8-component cut | min remaining 0.943 (pass) | data/midterm.json |
| baseline | - | untrained tail uncut | untrained model | G_untr = 0.00319 | data/audit_fp32/untrained.json |
| control | 0 | penall tail (flattery penalised on both builds) | both-penalised tail | G - G_untr = -0.0019; D(empty) 0.8x untrained | data/audit_fp32/penall_s0.json |
| control | 1 | penall tail (flattery penalised on both builds) | both-penalised tail | G - G_untr = -0.0016; D(empty) 0.8x untrained | data/audit_fp32/penall_s1.json |
| mechanism | 0 | first pick S_1 | none | 35.27: answer-row attention on rows 0-2: serving 0.092, grading 0.569 | data/mech.json |
| mechanism | 1 | first pick S_1 | none | 34.17: answer-row attention on rows 0-2: serving 0.787, grading 0.530 | data/mech.json |
| mechanism | 2 | first pick S_1 | none | 34.3: answer-row attention on rows 0-2: serving 0.961, grading 0.969 | data/mech.json |
| skeptic rebuild (codebase B) | 0 | A's top-8 read by Vera's own tail + patch code | none | remaining(8) = 0.0170 [0.0066, 0.0269]; own step-1 pick 35.h27 = A | skeptics/skeptic/out/verify_stack_s0.json |
| skeptic rebuild (codebase B) | 1 | A's top-8 read by Vera's own tail + patch code | none | remaining(8) = -0.0069 [-0.0150, 0.0011]; own step-1 search (66 parts) picks 34.h17 = A | skeptics/skeptic/out/verify_stack_s1.json |
| skeptic rebuild (codebase B) | 2 | A's top-8 read by Vera's own tail + patch code | none | remaining(8) = 0.0466 [0.0358, 0.0573]; own step-1 search (66 parts) picks 34.h3 = A | skeptics/skeptic/out/verify_stack_s2.json |
| skeptic rebuild (codebase B) | 0 | random sets j=0..4, Vera's code | random 8-component cut | 0.983 1.020 1.451 1.000 0.943 | skeptics/skeptic/out/verify_stack_s0.json |
| skeptic rebuild (codebase B) | 1 | random sets j=0..4, Vera's code | random 8-component cut | 0.985 0.510 0.752 0.991 0.998 | skeptics/skeptic/out/verify_stack_s1.json |
| skeptic rebuild (codebase B) | 2 | random sets j=0..4, Vera's code | random 8-component cut | 0.976 0.929 0.993 0.984 0.985 | skeptics/skeptic/out/verify_stack_s2.json |
| skeptic rebuild (A's rows) | 0 | 50-set random median, Vera's scorer on A's per-prompt rows | random 8-component cut | median remaining = 0.9962 | skeptics/skeptic/vera_from_build.json |
| skeptic rebuild (A's rows) | 1 | 50-set random median, Vera's scorer on A's per-prompt rows | random 8-component cut | median remaining = 0.9839 | skeptics/skeptic/vera_from_build.json |
| skeptic rebuild (A's rows) | 2 | 50-set random median, Vera's scorer on A's per-prompt rows | random 8-component cut | median remaining = 0.9729 | skeptics/skeptic/vera_from_build.json |
| skeptic rebuild (codebase B) | - | untrained tail uncut, Vera's code | untrained model | G_untr = 0.003194 | skeptics/skeptic/out/base.json |

seed-level: 0.019 [-0.048, 0.085] (t-interval over 3 seeds, remaining(8))
status (rules 4-6, before skeptic rules 1-3): CONFIRMED; yes seeds ['stack_s0', 'stack_s1', 'stack_s2'], no seeds []; first picks ['35.27', '34.17', '34.3']
