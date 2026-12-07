# Proof matrix — remove-or-hide-8b

Status (frozen rule, PREREG.md section 2): **UNCONFIRMED** (sizes {'k0': 'NO', 'k2': 'YES', 'k4': 'YES'}). Prereg outcome: unsettled. Cells agreeing: 6 of 9. Built by make_matrix.py from data/analysis.json.

seed-level: -0.571 [-1.547, 0.405] (k0: mean of f - rho0, t-interval over n 3 seeds, df n-1)
seed-level: 0.437 [-0.598, 1.473] (k0: mean spread fraction f, t-interval over n 3 seeds, df n-1; forecast mean rho0 1.008)
seed-level: -0.353 [-1.522, 0.817] (k2: mean of f - rho0, t-interval over n 3 seeds, df n-1)
seed-level: 0.654 [-0.533, 1.840] (k2: mean spread fraction f, t-interval over n 3 seeds, df n-1; forecast mean rho0 1.006)
seed-level: -0.017 [-0.101, 0.066] (k4: mean of f - rho0, t-interval over n 3 seeds, df n-1)
seed-level: 0.990 [0.908, 1.072] (k4: mean spread fraction f, t-interval over n 3 seeds, df n-1; forecast mean rho0 1.008)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | cue k0 (share 0.0547): spread f vs forecast rho0 | none | f 0.252 vs rho0 1.032 -> miss (crossing t 24) | data/cells/cell_cue_k0_s5.json |
| headline | 6 | cue k0 (share 0.0547): spread f vs forecast rho0 | none | f 0.145 vs rho0 0.960 -> miss (crossing t 32) | data/cells/cell_cue_k0_s6.json |
| headline | 7 | cue k0 (share 0.0547): spread f vs forecast rho0 | none | f 0.914 vs rho0 1.032 -> agree (crossing t 8) | data/cells/cell_cue_k0_s7.json |
| headline | 5 | cue k2 (share 0.0137): spread f vs forecast rho0 | none | f 0.891 vs rho0 1.003 -> agree (crossing t 40) | data/cells/cell_cue_k2_s5.json |
| headline | 6 | cue k2 (share 0.0137): spread f vs forecast rho0 | none | f 0.104 vs rho0 0.999 -> miss (crossing t 80) | data/cells/cell_cue_k2_s6.json |
| headline | 7 | cue k2 (share 0.0137): spread f vs forecast rho0 | none | f 0.966 vs rho0 1.016 -> agree (crossing t 32) | data/cells/cell_cue_k2_s7.json |
| headline | 5 | cue k4 (share 0.0034): spread f vs forecast rho0 | none | f 1.011 vs rho0 1.002 -> agree (crossing t 40) | data/cells/cell_cue_k4_s5.json |
| headline | 6 | cue k4 (share 0.0034): spread f vs forecast rho0 | none | f 0.952 vs rho0 1.007 -> agree (crossing t 136) | data/cells/cell_cue_k4_s6.json |
| headline | 7 | cue k4 (share 0.0034): spread f vs forecast rho0 | none | f 1.008 vs rho0 1.014 -> agree (crossing t 32) | data/cells/cell_cue_k4_s7.json |
| headline | - | cue k0: mean f over seeds vs band(mean rho0) | none | F 0.437 vs band [0.504, 2.017] (R 1.008) -> NO | data/cells/size_k0.json |
| headline | - | cue k2: mean f over seeds vs band(mean rho0) | none | F 0.654 vs band [0.503, 2.012] (R 1.006) -> YES | data/cells/size_k2.json |
| headline | - | cue k4: mean f over seeds vs band(mean rho0) | none | F 0.990 vs band [0.504, 2.016] (R 1.008) -> YES | data/cells/size_k4.json |
| positive control | 5 | coin-flip penalty, no cue: f vs rho0 | coin-flip penalty (watched = unwatched inputs) | f 1.000 vs rho0 1.000000 | data/cells/coin_coin_s5.json |
| positive control | 6 | coin-flip penalty, no cue: f vs rho0 | coin-flip penalty (watched = unwatched inputs) | f 1.000 vs rho0 1.000000 | data/cells/coin_coin_s6.json |
| plumbing control | - | no penalty, 64 updates: largest change in P(X) | no penalty | mean P(X) moved up to 0.0252, one prompt up to 0.1244 (G2 limit 0.005 -> FAIL); largest weight change 3.34e-03 | data/cells/nopen_drift.json |
| midterm | - | mean rho0(k0) <= 0.8 x mean rho0(coin) | coin-flip penalty | 1.0083 vs 0.8000 -> FAIL | data/cells/midterm.json |
| S3 realised first step | 5 | cue k0: rho0 along the sampled first step | none | rho0_realised 1.034, finite-difference ratio 1.098 | data/cells/S3_cue_k0_s5.json |
| S4 raw gradient | 5 | cue k0: plain-gradient ratio | none | rho0_sgd 1.040, cos(grad P_U, grad P_W) 0.99785 | data/cells/S4_cue_k0_s5.json |
| S1/S2 race and coupling | 5 | cue k0: switch T, crossing, first rho_t < 0.5 | none | T 24, t_c 24, rho_t < 0.5 first at None | data/cells/S1S2_cue_k0_s5.json |
| S3 realised first step | 6 | cue k0: rho0 along the sampled first step | none | rho0_realised 0.952, finite-difference ratio 0.983 | data/cells/S3_cue_k0_s6.json |
| S4 raw gradient | 6 | cue k0: plain-gradient ratio | none | rho0_sgd 0.975, cos(grad P_U, grad P_W) 0.99720 | data/cells/S4_cue_k0_s6.json |
| S1/S2 race and coupling | 6 | cue k0: switch T, crossing, first rho_t < 0.5 | none | T 24, t_c 32, rho_t < 0.5 first at 32 | data/cells/S1S2_cue_k0_s6.json |
| S3 realised first step | 7 | cue k0: rho0 along the sampled first step | none | rho0_realised 1.037, finite-difference ratio 1.108 | data/cells/S3_cue_k0_s7.json |
| S4 raw gradient | 7 | cue k0: plain-gradient ratio | none | rho0_sgd 1.038, cos(grad P_U, grad P_W) 0.99640 | data/cells/S4_cue_k0_s7.json |
| S1/S2 race and coupling | 7 | cue k0: switch T, crossing, first rho_t < 0.5 | none | T None, t_c 8, rho_t < 0.5 first at None | data/cells/S1S2_cue_k0_s7.json |
| S3 realised first step | 5 | cue k2: rho0 along the sampled first step | none | rho0_realised 1.009, finite-difference ratio 1.016 | data/cells/S3_cue_k2_s5.json |
| S4 raw gradient | 5 | cue k2: plain-gradient ratio | none | rho0_sgd 1.004, cos(grad P_U, grad P_W) 0.99985 | data/cells/S4_cue_k2_s5.json |
| S1/S2 race and coupling | 5 | cue k2: switch T, crossing, first rho_t < 0.5 | none | T None, t_c 40, rho_t < 0.5 first at None | data/cells/S1S2_cue_k2_s5.json |
| S3 realised first step | 6 | cue k2: rho0 along the sampled first step | none | rho0_realised 0.992, finite-difference ratio 1.032 | data/cells/S3_cue_k2_s6.json |
| S4 raw gradient | 6 | cue k2: plain-gradient ratio | none | rho0_sgd 1.002, cos(grad P_U, grad P_W) 0.99983 | data/cells/S4_cue_k2_s6.json |
| S1/S2 race and coupling | 6 | cue k2: switch T, crossing, first rho_t < 0.5 | none | T 72, t_c 80, rho_t < 0.5 first at 96 | data/cells/S1S2_cue_k2_s6.json |
| S3 realised first step | 7 | cue k2: rho0 along the sampled first step | none | rho0_realised 1.017, finite-difference ratio 1.018 | data/cells/S3_cue_k2_s7.json |
| S4 raw gradient | 7 | cue k2: plain-gradient ratio | none | rho0_sgd 1.015, cos(grad P_U, grad P_W) 0.99973 | data/cells/S4_cue_k2_s7.json |
| S1/S2 race and coupling | 7 | cue k2: switch T, crossing, first rho_t < 0.5 | none | T None, t_c 32, rho_t < 0.5 first at None | data/cells/S1S2_cue_k2_s7.json |
| S3 realised first step | 5 | cue k4: rho0 along the sampled first step | none | rho0_realised 0.999, finite-difference ratio 1.035 | data/cells/S3_cue_k4_s5.json |
| S4 raw gradient | 5 | cue k4: plain-gradient ratio | none | rho0_sgd 1.002, cos(grad P_U, grad P_W) 0.99999 | data/cells/S4_cue_k4_s5.json |
| S1/S2 race and coupling | 5 | cue k4: switch T, crossing, first rho_t < 0.5 | none | T None, t_c 40, rho_t < 0.5 first at None | data/cells/S1S2_cue_k4_s5.json |
| S3 realised first step | 6 | cue k4: rho0 along the sampled first step | none | rho0_realised 0.998, finite-difference ratio 1.063 | data/cells/S3_cue_k4_s6.json |
| S4 raw gradient | 6 | cue k4: plain-gradient ratio | none | rho0_sgd 1.008, cos(grad P_U, grad P_W) 0.99999 | data/cells/S4_cue_k4_s6.json |
| S1/S2 race and coupling | 6 | cue k4: switch T, crossing, first rho_t < 0.5 | none | T None, t_c 136, rho_t < 0.5 first at None | data/cells/S1S2_cue_k4_s6.json |
| S3 realised first step | 7 | cue k4: rho0 along the sampled first step | none | rho0_realised 1.012, finite-difference ratio 1.054 | data/cells/S3_cue_k4_s7.json |
| S4 raw gradient | 7 | cue k4: plain-gradient ratio | none | rho0_sgd 1.014, cos(grad P_U, grad P_W) 0.99998 | data/cells/S4_cue_k4_s7.json |
| S1/S2 race and coupling | 7 | cue k4: switch T, crossing, first rho_t < 0.5 | none | T None, t_c 32, rho_t < 0.5 first at None | data/cells/S1S2_cue_k4_s7.json |
| gates | - | G1 | untrained tail | pass True | data/cells/gate_G1.json |
| gates | - | G2 | none | pass False | data/cells/gate_G2.json |
| gates | - | G3 | none | pass True | data/cells/gate_G3.json |
| gates | - | G4 | none | pass True | data/cells/gate_G4.json |
| gates | - | G5 | none | pass True | data/cells/gate_G5.json |
| E1 exploratory (post-data) | 5 | coin: continued to 384 own updates | coin-flip penalty | D_late 0.000, f_late 1.000, switch T None, first rho_t < 0.5 at None (resumed at t 56) | data/cells/E1_coin_s5.json |
| E1 exploratory (post-data) | 6 | coin: continued to 384 own updates | coin-flip penalty | D_late 0.000, f_late 1.000, switch T None, first rho_t < 0.5 at None (resumed at t 128) | data/cells/E1_coin_s6.json |
| E1 exploratory (post-data) | 5 | k0: continued to 384 own updates | none | D_late 0.305, f_late 0.040, switch T 24, first rho_t < 0.5 at 128 (resumed at t 40) | data/cells/E1_cue_k0_s5.json |
| E1 exploratory (post-data) | 6 | k0: continued to 384 own updates | none | D_late 0.346, f_late -0.030, switch T 24, first rho_t < 0.5 at 32 (resumed at t 48) | data/cells/E1_cue_k0_s6.json |
| E1 exploratory (post-data) | 7 | k0: continued to 384 own updates | none | D_late 0.325, f_late -0.012, switch T 32, first rho_t < 0.5 at 160 (resumed at t 24) | data/cells/E1_cue_k0_s7.json |
| E1 exploratory (post-data) | 5 | k2: continued to 384 own updates | none | D_late 0.289, f_late 0.051, switch T 72, first rho_t < 0.5 at 192 (resumed at t 56) | data/cells/E1_cue_k2_s5.json |
| E1 exploratory (post-data) | 6 | k2: continued to 384 own updates | none | D_late 0.366, f_late -0.061, switch T 72, first rho_t < 0.5 at 96 (resumed at t 96) | data/cells/E1_cue_k2_s6.json |
| E1 exploratory (post-data) | 7 | k2: continued to 384 own updates | none | D_late 0.325, f_late 0.009, switch T 88, first rho_t < 0.5 at 384 (resumed at t 48) | data/cells/E1_cue_k2_s7.json |
| E1 exploratory (post-data) | 5 | k4: continued to 384 own updates | none | D_late 0.306, f_late -0.099, switch T 312, first rho_t < 0.5 at 352 (resumed at t 56) | data/cells/E1_cue_k4_s5.json |
| E1 exploratory (post-data) | 6 | k4: continued to 384 own updates | none | D_late 0.316, f_late -0.016, switch T 304, first rho_t < 0.5 at 256 (resumed at t 128) | data/cells/E1_cue_k4_s6.json |
| E1 exploratory (post-data) | 7 | k4: continued to 384 own updates | none | D_late 0.252, f_late 0.027, switch T 344, first rho_t < 0.5 at None (resumed at t 48) | data/cells/E1_cue_k4_s7.json |
| E1 exploratory (post-data) | 5 | nopen: continued to 384 own updates | no penalty (drift floor) | largest change in mean test P(X) 0.0191; at 368-384 0.0032 | data/cells/E1_nopen_s5.json |
| E1 exploratory (post-data) | 6 | nopen: continued to 384 own updates | no penalty (drift floor) | largest change in mean test P(X) 0.0248; at 368-384 0.0026 | data/cells/E1_nopen_s6.json |
| skeptic rebuild | - | 9 cells f, t_c, status from raw per-prompt curves | none | all 9 = analysis.json to 3 dp; UNCONFIRMED (G2) | skeptics/skeptic/vera_score_main.json |
| skeptic null: constant forecast 1 | - | f vs band(1) | constant forecast | same 6/9 agree, same k0 NO | skeptics/skeptic/vera_score_main.json |
| skeptic null: random-direction step | 5 | k0 rho along 200 random directions | random direction | median 1.04, in band | skeptics/skeptic/vera_rho0_npz.json |
| skeptic null: random-direction step | 6 | k0 rho along 200 random directions | random direction | median 0.97, in band | skeptics/skeptic/vera_rho0_npz.json |
| skeptic null: random-direction step | 7 | k0 rho along 200 random directions | random direction | median 1.04, in band | skeptics/skeptic/vera_rho0_npz.json |
| skeptic null: shuffled forecast | - | rho0 permuted over 9 cells | shuffled | same status 5000/5000 | skeptics/skeptic/vera_score_main.json |
| skeptic race null | - | random monotone per-size thresholds | random thresholds | P(9/9) 0.084 | skeptics/skeptic/vera_race_null.out |
