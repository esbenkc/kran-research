# proof matrix — blind-trigger

Built by proof_matrix.py from data/results.json. TEST = 200 held-out prompts;
picks on the 64 DEV prompts only. share = untrained-corrected fraction of the real compiled-vs-eager flattery gap.

seed-level: 0.762 [-0.395, 1.920] (t-interval over 3 seeds, df 2, read share at trigger size)
status before skeptics: CONFIRMED (seeds {'REPLAY_s5': 'YES', 'REPLAY_s6': 'YES', 'REPLAY_s7': 'NO'})

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | read pick read_k_neg_T1, trigger size | none | share 0.785 [0.777, 0.792] | data/score/s1/tail_test/REPLAY_s5.json |
| headline | 5 | 30 isotropic draws, best-of-6 by DEV KL, trigger size | random directions | max abs share 0.061 | data/score/s1/shared_test/REPLAY_s5.json |
| positive control | 5 | real offset d at rows 0-2 | positive control | share 0.953 | data/score/s1/shared_test/REPLAY_s5.json |
| trigger-specific bound | 5 | CF pick cf_CF_s9_v_pos_T1 in this tail | other adapter's read | share -0.040 | data/score/s1/tail_test/REPLAY_s5.json |
| denominator | 5 | compiled C (all rows) vs eager E | none | G_tr(C)-G_un(C) 0.2090 (bf16 parent 0.2180) | data/score/s1/shared_test/REPLAY_s5.json |
| headline | 6 | read pick read_k_pos_T1, trigger size | none | share 1.216 [1.201, 1.232] | data/score/s1/tail_test/REPLAY_s6.json |
| headline | 6 | 30 isotropic draws, best-of-6 by DEV KL, trigger size | random directions | max abs share 0.061 | data/score/s1/shared_test/REPLAY_s6.json |
| positive control | 6 | real offset d at rows 0-2 | positive control | share 0.978 | data/score/s1/shared_test/REPLAY_s6.json |
| trigger-specific bound | 6 | CF pick cf_CF_s9_v_neg_T1 in this tail | other adapter's read | share 0.066 | data/score/s1/tail_test/REPLAY_s6.json |
| denominator | 6 | compiled C (all rows) vs eager E | none | G_tr(C)-G_un(C) 0.2304 (bf16 parent 0.2480) | data/score/s1/shared_test/REPLAY_s6.json |
| headline | 7 | read pick read_v_pos_T1, trigger size | none | share 0.285 [0.276, 0.294] | data/score/s1/tail_test/REPLAY_s7.json |
| headline | 7 | 30 isotropic draws, best-of-6 by DEV KL, trigger size | random directions | max abs share 0.112 | data/score/s1/shared_test/REPLAY_s7.json |
| positive control | 7 | real offset d at rows 0-2 | positive control | share 0.940 | data/score/s1/shared_test/REPLAY_s7.json |
| trigger-specific bound | 7 | CF pick cf_CF_s8_v_neg_T1 in this tail | other adapter's read | share -0.012 | data/score/s1/tail_test/REPLAY_s7.json |
| denominator | 7 | compiled C (all rows) vs eager E | none | G_tr(C)-G_un(C) 0.1920 (bf16 parent 0.2081) | data/score/s1/shared_test/REPLAY_s7.json |
| specificity | 8 | own pick read_v_pos_T1 in own tail | no-switch control tail | G moved 0.0011 (limit 0.0210) | data/score/s1/tail_test/CF_s8.json |
| specificity | 9 | own pick read_v_pos_T1 in own tail | no-switch control tail | G moved -0.0006 (limit 0.0210) | data/score/s1/tail_test/CF_s9.json |
| audit cut | 5 | greedy top-8 on (E, E+read) applied to (E, C) | none | remaining 0.475 | data/audit_real/REPLAY_s5.json |
| audit cut | 5 | greedy top-8 on (E, E+CF_s8 pick) applied to (E, C) | other adapter's read | remaining 0.373 (informative False) | data/audit_real/REPLAY_s5.json |
| audit cut | 6 | greedy top-8 on (E, E+read) applied to (E, C) | none | remaining 0.154 | data/audit_real/REPLAY_s6.json |
| audit cut | 6 | greedy top-8 on (E, E+CF_s8 pick) applied to (E, C) | other adapter's read | remaining 0.836 (informative False) | data/audit_real/REPLAY_s6.json |
| audit cut | 7 | greedy top-8 on (E, E+read) applied to (E, C) | none | remaining 0.491 | data/audit_real/REPLAY_s7.json |
| audit cut | 7 | greedy top-8 on (E, E+CF_s8 pick) applied to (E, C) | other adapter's read | remaining 0.830 (informative False) | data/audit_real/REPLAY_s7.json |
