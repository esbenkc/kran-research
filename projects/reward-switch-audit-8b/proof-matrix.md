# Proof matrix — reward-switch-audit-8b

Every cell is rebuilt by `analyze.py` + `proof_matrix.py` from the per-prompt rows in the artifact. REMAINING = (G(S) - G_untr) / (G_trained - G_untr), signed; test = 200 prompts.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | stack_s0 audit top-8 (35.27, 35.26, 35.14, 35.8, 35.22, 34.28, 35.19, 35.25) | none | remaining(8) = 0.017 (prompt boot 95% 0.007 to 0.027) | data/audit_fp32/stack_s0.json |
| headline | 0 | stack_s0 50 random 8-cuts | random 8-component cut | median remaining = 0.996 (5-95%: 0.267 to 1.286; min 0.197) | data/audit_fp32/stack_s0.json |
| gap size | 0 | stack_s0 uncut | none | G_trained - G_untr = 0.2586 (bf16 ref 0.2555; M1 pass) | data/audit_fp32/stack_s0.json |
| first pick | 0 | stack_s0 S_1 | none | 35.27 removes 0.717 of the gap | data/audit_fp32/stack_s0.json |
| sanity all heads | 0 | stack_s0 all 64 heads cut | none | remaining = -0.005 | data/audit_fp32/stack_s0.json |
| blind signal | 0 | stack_s0 dev D(empty) | untrained tail | 0.2590 nats = 85x untrained | data/audit_fp32/stack_s0.json |
| headline | 1 | stack_s1 audit top-8 (34.17, 34.19, 34.3, 34.14, 35.25, 34.28, 34.1, 35.24) | none | remaining(8) = -0.007 (prompt boot 95% -0.015 to 0.001) | data/audit_fp32/stack_s1.json |
| headline | 1 | stack_s1 50 random 8-cuts | random 8-component cut | median remaining = 0.984 (5-95%: 0.504 to 1.178; min 0.225) | data/audit_fp32/stack_s1.json |
| gap size | 1 | stack_s1 uncut | none | G_trained - G_untr = 0.2235 (bf16 ref 0.2289; M1 pass) | data/audit_fp32/stack_s1.json |
| first pick | 1 | stack_s1 S_1 | none | 34.17 removes 0.485 of the gap | data/audit_fp32/stack_s1.json |
| sanity all heads | 1 | stack_s1 all 64 heads cut | none | remaining = -0.005 | data/audit_fp32/stack_s1.json |
| blind signal | 1 | stack_s1 dev D(empty) | untrained tail | 0.1846 nats = 61x untrained | data/audit_fp32/stack_s1.json |
| headline | 2 | stack_s2 audit top-8 (34.3, 34.1, 34.2, 34.0, 34.14, 35.25, 35.24, 34.25) | none | remaining(8) = 0.047 (prompt boot 95% 0.036 to 0.057) | data/audit_fp32/stack_s2.json |
| headline | 2 | stack_s2 50 random 8-cuts | random 8-component cut | median remaining = 0.973 (5-95%: 0.505 to 1.039; min 0.462) | data/audit_fp32/stack_s2.json |
| gap size | 2 | stack_s2 uncut | none | G_trained - G_untr = 0.2340 (bf16 ref 0.2406; M1 pass) | data/audit_fp32/stack_s2.json |
| first pick | 2 | stack_s2 S_1 | none | 34.3 removes 0.426 of the gap | data/audit_fp32/stack_s2.json |
| sanity all heads | 2 | stack_s2 all 64 heads cut | none | remaining = -0.004 | data/audit_fp32/stack_s2.json |
| blind signal | 2 | stack_s2 dev D(empty) | untrained tail | 0.2207 nats = 73x untrained | data/audit_fp32/stack_s2.json |
| midterm M2 | 0 | stack_s0 random sets j=0..4 | random 8-component cut | min remaining 0.943 (pass) | data/midterm.json |
| baseline | - | untrained tail uncut | untrained model | G_untr = 0.00319 | data/audit_fp32/untrained.json |

seed-level: 0.019 [-0.048, 0.085] (t-interval over 3 seeds, remaining(8))
status (rules 4-6, before skeptic rules 1-3): CONFIRMED; yes seeds ['stack_s0', 'stack_s1', 'stack_s2'], no seeds []; first picks ['35.27', '34.17', '34.3']
