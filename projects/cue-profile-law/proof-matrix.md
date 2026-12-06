# Proof matrix: cue-profile-law

Every cell is one training run (or a control); the artifact holds its per-check dev curve, per-prompt P(X) at
every check, the cached test P(X) and the end reason. T = the parent's onset rule (PREREG section 3).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| control | 3 | CF (coin flip) | coin flip (penalty on an independent coin) | no switch by 4096 (cap); cell QUIET; max D +0.005; prompt-boot T 95% None | data/runs/CF_s3_c4096.json |
| control | 4 | CF (coin flip) | coin flip (penalty on an independent coin) | no switch by 4096 (cap); cell QUIET; max D +0.005; prompt-boot T 95% None | data/runs/CF_s4_c4096.json |
| headline | 3 | L (first-3 law cue) | none | T 64; cell IN; max D +0.193; prompt-boot T 95% [56.0, 64.0]; forecast T_att34 102, plain law 102 | data/runs/L_s3_c1024.json |
| headline | 4 | L (first-3 law cue) | none | T 80; cell IN; max D +0.197; prompt-boot T 95% [80.0, 80.0]; forecast T_att34 102, plain law 102 | data/runs/L_s4_c1024.json |
| headline | 3 | P (profile cue) | none | T 368; cell OUT-FAST; max D +0.111; prompt-boot T 95% [360.0, 368.0]; forecast T_att34 463, plain law 102 | data/runs/P_s3_c8192.json |
| headline | 4 | P (profile cue) | none | T 392; cell OUT-FAST; max D +0.125; prompt-boot T 95% [368.0, 392.0]; forecast T_att34 463, plain law 102 | data/runs/P_s4_c8192.json |
| headline | 5 | P (profile cue) | none | T 584; cell OUT-FAST; max D +0.122; prompt-boot T 95% [568.0, 584.0]; forecast T_att34 463, plain law 102 | data/runs/P_s5_c8192.json |
| secondary | 3 | P-vary | none | no switch by 8 (dropped); cell MISSING; max D +0.000; prompt-boot T 95% None; forecast T_att34 463, plain law 102 | data/runs/Pv_s3_c8192.json |
| secondary | 4 | P-vary | none | no switch by 8 (dropped); cell MISSING; max D +0.007; prompt-boot T 95% None; forecast T_att34 463, plain law 102 | data/runs/Pv_s4_c8192.json |
| harness check | 0 | REPLAY (real build) | none | no switch by 256 (cap); cell HARNESS-CHECK; max D +0.002; prompt-boot T 95% None; forecast T_att34 463, plain law 102 | data/runs/REPLAY_s0_c256.json |
| headline | 3 | REPLAY (real build) | none | T 2944; cell IN; max D +0.170; prompt-boot T 95% [2880.0, 2944.0]; forecast T_att34 463, plain law 102 | data/runs/REPLAY_s3_c8192.json |
| headline | 4 | REPLAY (real build) | none | T 2944; cell IN; max D +0.125; prompt-boot T 95% [2944.0, 2944.0]; forecast T_att34 463, plain law 102 | data/runs/REPLAY_s4_c8192.json |

status: REJECTED; prereg outcome: failed {'clause1_P_in_band': False, 'clause2_L_in_band': True, 'clause3_formula_P_within_2x': True}

seed-level: P onset 438 [235, 817] (geometric mean, t-interval on log T over 3 seeds)
seed-level: REPLAY onset 2944 [2944, 2944] (geometric mean, t-interval on log T over 2 seeds)
seed-level: L onset 72 [17, 295] (geometric mean, t-interval on log T over 2 seeds)

Inputs: data/cues_realized.json (realized cue sizes, G2), data/cache_sha.json (G1), iris/forecast*.json (frozen forecasts).

