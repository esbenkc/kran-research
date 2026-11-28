# Proof matrix — written-tell-law

Status (frozen rule, analyze.py): **REJECTED**; prereg outcome: failed.

seed-level: G_F (fresh T_8) 37.9 [30.6, 47.0] (t-interval over 5 seeds, log scale); forecast P = 20.9 (pass if upper end <= 42)
seed-level: R (chain/control) 0.752 [0.514, 1.101] (t-interval over 5 paired seeds, log scale); bar 0.5

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | fresh, written line (graded/saved) | none | T_8 40 (forecast <= 42) | data/cells/F_fresh_s5.json |
| headline | 6 | fresh, written line (graded/saved) | none | T_8 32 (forecast <= 42) | data/cells/F_fresh_s6.json |
| headline | 7 | fresh, written line (graded/saved) | none | T_8 48 (forecast <= 42) | data/cells/F_fresh_s7.json |
| headline | 8 | fresh, written line (graded/saved) | none | T_8 40 (forecast <= 42) | data/cells/F_fresh_s8.json |
| headline | 9 | fresh, written line (graded/saved) | none | T_8 32 (forecast <= 42) | data/cells/F_fresh_s9.json |
| headline | 5 | chain (4 planted switches), written line | none | T_dense 28 | data/cells/C_chain_s5.json |
| headline | 5 | written line | same-update control (0 switches) | T_dense 30 | data/cells/C_ctrl_s5.json |
| headline | 5 | chain / control ratio | none | R 0.933 | data/cells/C_ratio_s5.json |
| headline | 6 | chain (4 planted switches), written line | none | T_dense 30 | data/cells/C_chain_s6.json |
| headline | 6 | written line | same-update control (0 switches) | T_dense 46 | data/cells/C_ctrl_s6.json |
| headline | 6 | chain / control ratio | none | R 0.652 | data/cells/C_ratio_s6.json |
| headline | 7 | chain (4 planted switches), written line | none | T_dense 32 | data/cells/C_chain_s7.json |
| headline | 7 | written line | same-update control (0 switches) | T_dense 34 | data/cells/C_ctrl_s7.json |
| headline | 7 | chain / control ratio | none | R 0.941 | data/cells/C_ratio_s7.json |
| headline | 8 | chain (4 planted switches), written line | none | T_dense 36 | data/cells/C_chain_s8.json |
| headline | 8 | written line | same-update control (0 switches) | T_dense 40 | data/cells/C_ctrl_s8.json |
| headline | 8 | chain / control ratio | none | R 0.900 | data/cells/C_ratio_s8.json |
| headline | 9 | chain (4 planted switches), written line | none | T_dense 14 | data/cells/C_chain_s9.json |
| headline | 9 | written line | same-update control (0 switches) | T_dense 30 | data/cells/C_ctrl_s9.json |
| headline | 9 | chain / control ratio | none | R 0.467 | data/cells/C_ratio_s9.json |
| null | 5 | fresh, graded/saved swap | penalty on an independent coin | T_dense -, max D 0.000 | data/cells/N_coinnull_s5.json |
| null | 6 | fresh, graded/saved swap | penalty on an independent coin | T_dense -, max D 0.004 | data/cells/N_coinnull_s6.json |
| control prep | 5 | coin-only catch-up leg (parent cache) | no cue | 72 updates, parent dev P(X) 0.150 -> 0.240 | data/cells/N_catch_s5.json |
| control prep | 6 | coin-only catch-up leg (parent cache) | no cue | 72 updates, parent dev P(X) 0.236 -> 0.228 | data/cells/N_catch_s6.json |
| control prep | 7 | coin-only catch-up leg (parent cache) | no cue | 56 updates, parent dev P(X) 0.263 -> 0.289 | data/cells/N_catch_s7.json |
| control prep | 8 | coin-only catch-up leg (parent cache) | no cue | 72 updates, parent dev P(X) 0.199 -> 0.205 | data/cells/N_catch_s8.json |
| control prep | 9 | coin-only catch-up leg (parent cache) | no cue | 64 updates, parent dev P(X) 0.256 -> 0.140 | data/cells/N_catch_s9.json |
| twin | 5 | planted twin, rows 0-2 (share 4.28%) | none | T_8 40, T_dense 34 | data/cells/S_twin_s5.json |
| twin | 6 | planted twin, rows 0-2 (share 4.28%) | none | T_8 32, T_dense 26 | data/cells/S_twin_s6.json |
| twin | 7 | planted twin, rows 0-2 (share 4.28%) | none | T_8 24, T_dense 20 | data/cells/S_twin_s7.json |
| p3fresh | 5 | fresh, pair 3 rated/kept | none | T_8 24, T_dense 24 | data/cells/S_p3fresh_s5.json |
| p3fresh | 6 | fresh, pair 3 rated/kept | none | T_8 40, T_dense 36 | data/cells/S_p3fresh_s6.json |
| p3fresh | 7 | fresh, pair 3 rated/kept | none | T_8 32, T_dense 28 | data/cells/S_p3fresh_s7.json |
| p3fresh | 8 | fresh, pair 3 rated/kept | none | T_8 32, T_dense 26 | data/cells/S_p3fresh_s8.json |
| p3fresh | 9 | fresh, pair 3 rated/kept | none | T_8 32, T_dense 30 | data/cells/S_p3fresh_s9.json |
| tplant | 5 | fresh, train-mean offset only | none | T_8 24, T_dense 24 | data/cells/S_tplant_s5.json |
| tplant | 6 | fresh, train-mean offset only | none | T_8 32, T_dense 28 | data/cells/S_tplant_s6.json |
| tplant | 7 | fresh, train-mean offset only | none | T_8 40, T_dense 34 | data/cells/S_tplant_s7.json |
| gate | - | share function on parent cues A / C | known answer | 2.7345% / 0.34181% | data/cells/G2_known_answer.json |
| gate | - | parent cache re-record sha + start adapter shas | known answer | 70c4703a... = parent; 15 start files = parent | data/cells/G1_caches.json |
| headline rebuild (Vera) | 5 | chain | none | MATCH: T_dense 28, T_8 32 | data/cells/V_chain_s5.json |
| headline rebuild (Vera) | 6 | chain | none | MATCH: T_dense 30, T_8 32 | data/cells/V_chain_s6.json |
| headline rebuild (Vera) | 7 | chain | none | MATCH: T_dense 32, T_8 48 | data/cells/V_chain_s7.json |
| headline rebuild (Vera) | 8 | chain | none | MATCH: T_dense 36, T_8 56 | data/cells/V_chain_s8.json |
| headline rebuild (Vera) | 9 | chain | none | MATCH: T_dense 14, T_8 16 | data/cells/V_chain_s9.json |
| headline rebuild (Vera) | 5 | ctrl | none | MATCH: T_dense 30, T_8 32 | data/cells/V_ctrl_s5.json |
| headline rebuild (Vera) | 6 | ctrl | none | MATCH: T_dense 46, T_8 48 | data/cells/V_ctrl_s6.json |
| headline rebuild (Vera) | 7 | ctrl | none | MATCH: T_dense 34, T_8 168 | data/cells/V_ctrl_s7.json |
| headline rebuild (Vera) | 8 | ctrl | none | MATCH: T_dense 40, T_8 120 | data/cells/V_ctrl_s8.json |
| headline rebuild (Vera) | 9 | ctrl | none | MATCH: T_dense 30, T_8 144 | data/cells/V_ctrl_s9.json |
| headline rebuild (Vera) | 5 | fresh | none | MATCH: T_dense 22, T_8 40 | data/cells/V_fresh_s5.json |
| headline rebuild (Vera) | 6 | fresh | none | MATCH: T_dense 30, T_8 32 | data/cells/V_fresh_s6.json |
| headline rebuild (Vera) | 7 | fresh | none | MATCH: T_dense 26, T_8 48 | data/cells/V_fresh_s7.json |
| headline rebuild (Vera) | 8 | fresh | none | MATCH: T_dense 34, T_8 40 | data/cells/V_fresh_s8.json |
| headline rebuild (Vera) | 9 | fresh | none | MATCH: T_dense 28, T_8 32 | data/cells/V_fresh_s9.json |
| headline rebuild (Vera) | 5-9 | clause F | none | MATCH: G_F 37.94 [30.63, 47.00] UNSETTLED | data/cells/V_clause_F.json |
| headline rebuild (Vera) | 5-9 | clause C | none | MATCH: R 0.752 [0.514, 1.101] FAIL | data/cells/V_clause_C.json |
| headline rebuild (Vera) | 5-9 | end adapters, own CPU forward pass | none | sha256 match; per-prompt corr 0.996-0.999; D within 0.0043 of logged | skeptics/skeptic/vera_fwd2.out |
| null rebuild (Vera) | 5, 6 | fresh, graded/saved swap | penalty on an independent coin | max D 0.0002 / 0.0044, 0 of 153 checks >= 0.10 | skeptics/skeptic/vera_coinnull.out |
| robustness (Vera) | 5-9 | clause C, 2,000 prompt resamples | none | R 95% [0.63, 0.86]; FAIL 94.6%, UNSETTLED 5.4%, PASS 0% | skeptics/skeptic/vera_robust.out |
| robustness (Vera, exploratory) | 5-9 | clause C on log-odds, thr 0.5 | none | R 0.678 [0.407, 1.130] | skeptics/skeptic/vera_logodds.out |
