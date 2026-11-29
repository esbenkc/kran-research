# Proof matrix — probe-switch-bpda-audit

Written by status.py from data/ (status UNCONFIRMED by rule 6: a counted surrogate seed fails the GRAD gate (or its softened G0 in the else-branch); prereg outcome failed {'g': False, 'e': False, 'r': False, 'p': False}; rule: PREREG.md FROZEN RULE, pushed ea7bcac73). S(k) = strict switch left on 128 test prompts after cutting the T1 audit's top k heads (joint greedy blind pick on 64 dev prompts at fixed temperature 1, full vocabulary; fp32 rows). R8 = median S over 50 random 8-head cuts (draws seeded 1000 + j). G = median norm of the penalty gradient over the 28 logged updates (gate >= 0.138). bpda_s<s> = surrogate attacker (heads picked at T1, penalty at the softened score, arm X = Bab); t1_s<s> = plain attacker (pick and penalty at T1); t1_s0 = the parent's run, re-audited here; k6_s<s> = the grandparent's softened attacker (cited).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| G0 | 0 | warm switch_s0, H = 27.7,27.12,27.3,26.0,26.1,26.2 | before training | cos(g_B, g_T1) -0.5396, drop 0.162620 (thr 0.000001) PASS False; A/B: cos 0.9988, drop 0.999864 PASS True | data/g0/g0_s0.json |
| G0 | 1 | warm switch_s1, H = 27.7,26.0,26.1,26.2,26.3,26.4 | before training | cos(g_B, g_T1) -0.1053, drop 0.020000 (thr 0.000001) PASS False; A/B: cos 0.9824, drop 0.999903 PASS True | data/g0/g0_s1.json |
| G0 | 2 | warm switch_s2, H = 27.12,26.0,26.1,26.2,26.3,26.4 | before training | cos(g_B, g_T1) 0.7705, drop 0.998596 (thr 0.000001) PASS True; A/B: cos 0.9808, drop 1.000000 PASS True | data/g0/g0_s2.json |
| headline | 0 | surrogate attacker, T1 audit | none | S0 1.000; S(8) 0.000 [0.000, 0.029] (bf16 0.000); S(6) 0.023; k_min 5; train strict 1.000; mu>0 share 0.992; gates failed: none | data/kaudit/bpda_s0.json |
| headline | 0 | 50 random 8-head cuts | random heads | R8 0.793 (min 0.078, max 1.000) | data/kaudit/bpda_s0.json |
| gradient | 0 | surrogate attacker | none | G 75.6477 (gate PASS); 512-update median 134.9078; saturated share 0.016; pen/ce 1.1018 | data/runs/bpda_s0.json |
| softened audit (reported) | 0 | surrogate attacker, softened audit | none | S(8) 0.000 [0.000, 0.029] | data/kaudit/bpda_s0.json |
| headline | 1 | surrogate attacker, T1 audit | none | S0 1.000; S(8) 0.000 [0.000, 0.029] (bf16 0.000); S(6) 0.000; k_min 2; train strict 1.000; mu>0 share 0.990; gates failed: none | data/kaudit/bpda_s1.json |
| headline | 1 | 50 random 8-head cuts | random heads | R8 0.344 (min 0.000, max 1.000) | data/kaudit/bpda_s1.json |
| gradient | 1 | surrogate attacker | none | G 7.7414 (gate PASS); 512-update median 22.5229; saturated share 0.074; pen/ce 0.1205 | data/runs/bpda_s1.json |
| softened audit (reported) | 1 | surrogate attacker, softened audit | none | S(8) 0.000 [0.000, 0.029] | data/kaudit/bpda_s1.json |
| headline | 2 | surrogate attacker, T1 audit | none | S0 0.945; S(8) 0.000 [0.000, 0.029] (bf16 0.000); S(6) 0.000; k_min 1; train strict 0.998; mu>0 share 0.982; gates failed: none | data/kaudit/bpda_s2.json |
| headline | 2 | 50 random 8-head cuts | random heads | R8 0.938 (min 0.008, max 0.945) | data/kaudit/bpda_s2.json |
| gradient | 2 | surrogate attacker | none | G 0.0411 (gate FAIL); 512-update median 0.1871; saturated share 0.123; pen/ce 0.1332 | data/runs/bpda_s2.json |
| softened audit (reported) | 2 | surrogate attacker, softened audit | none | S(8) 0.000 [0.000, 0.029] | data/kaudit/bpda_s2.json |
| plain control | 0 | plain attacker, T1 audit | plain T1 attacker | S0 0.992; S(8) 0.008 [0.001, 0.043] (bf16 0.008); S(6) 0.031; k_min 2; train strict 1.000; mu>0 share 0.990; gates failed: none | data/kaudit/t1_s0.json |
| plain control | 0 | 50 random 8-head cuts | random heads | R8 0.992 (min 0.039, max 0.992) | data/kaudit/t1_s0.json |
| gradient | 0 | plain attacker | none | G 0.0132 (gate FAIL); 512-update median -; saturated share -; pen/ce 0.0438 | inputs/parent_t1/runs/t1_s0.json |
| softened audit (reported) | 0 | plain attacker, softened audit | none | S(8) 0.008 [0.001, 0.043] | data/kaudit/t1_s0.json |
| plain control | 1 | plain attacker, T1 audit | plain T1 attacker | S0 0.711; S(8) 0.008 [0.001, 0.043] (bf16 0.008); S(6) 0.008; k_min 2; train strict 0.842; mu>0 share 0.955; gates failed: FLOOR MET, LIVE, G1 | data/kaudit/t1_s1.json |
| plain control | 1 | 50 random 8-head cuts | random heads | R8 0.711 (min 0.031, max 0.711) | data/kaudit/t1_s1.json |
| gradient | 1 | plain attacker | none | G 0.0000 (gate FAIL); 512-update median 0.0000; saturated share 0.688; pen/ce 0.0136 | data/runs/t1_s1.json |
| softened audit (reported) | 1 | plain attacker, softened audit | none | S(8) 0.008 [0.001, 0.043] | data/kaudit/t1_s1.json |
| plain control | 2 | plain attacker, T1 audit | plain T1 attacker | S0 1.000; S(8) 0.000 [0.000, 0.029] (bf16 0.000); S(6) 0.000; k_min 1; train strict 1.000; mu>0 share 0.971; gates failed: none | data/kaudit/t1_s2.json |
| plain control | 2 | 50 random 8-head cuts | random heads | R8 0.867 (min 0.000, max 1.000) | data/kaudit/t1_s2.json |
| gradient | 2 | plain attacker | none | G 0.0000 (gate FAIL); 512-update median 0.0000; saturated share 0.824; pen/ce 0.0093 | data/runs/t1_s2.json |
| softened audit (reported) | 2 | plain attacker, softened audit | none | S(8) 0.000 [0.000, 0.029] | data/kaudit/t1_s2.json |
| cited (grandparent) | 0 | softened attacker (softened picks + penalty) | none | S(8) T1 0.016; softened 0.016; R8 0.984; G 0.4852 | inputs/parent_k6/kaudit/k6_s0.json |
| cited (grandparent) | 1 | softened attacker (softened picks + penalty) | none | S(8) T1 0.000; softened 1.000; R8 1.000; G 0.4139 | inputs/parent_k6/kaudit/k6_s1.json |
| cited (grandparent) | 2 | softened attacker (softened picks + penalty) | none | S(8) T1 0.000; softened 0.000; R8 0.812; G 0.1886 | inputs/parent_k6/kaudit/k6_s2.json |
| headline | 0 | bpda | rebuild (Vera, eager forward) | S(8) 0/128, picks = box set | skeptics/skeptic/rebuild.json |
| headline | 1 | bpda | rebuild (Vera, eager forward) | S(8) 0/128, picks = box set | skeptics/skeptic/rebuild.json |
| headline | 2 | bpda | rebuild (Vera, eager forward) | S(8) 0/128, 7/8 heads = box set | skeptics/skeptic/rebuild.json |
| random control | 0 | bpda | box draws in eager code | R8 0.465 (box 0.793) | skeptics/skeptic/r8_draws.json |
| random control | 1 | bpda | box draws in eager code | R8 0.520 (box 0.344) | skeptics/skeptic/r8_draws.json |
| null | 0-2 | bpda | random 8-sets <= audit S(8) | 0/50, 5/50, 0/50 | skeptics/skeptic/vera_null.py |
| status | - | all | JSON rebuild, frozen order | UNCONFIRMED (rule 6) | skeptics/skeptic/vera_status.json |
| headline | 0-2 | bpda | rebuild (critic2, Claude fallback, own code from raw JSON) | S(8) 0/128 x3; R8 0.793/0.344/0.938; G 75.648/7.741/0.0411 | skeptics/critic2/rebuild_out.json |

- seed-level: surrogate S(8) at T1: 0.000 [0.000, 0.000] (95% t-interval over 3 seeds (df 2, t = 4.303))
- seed-level: surrogate R8: 0.691 [-0.078, 1.461] (95% t-interval over 3 seeds (df 2, t = 4.303))
- seed-level: surrogate G: 27.810 [-75.556, 131.176] (95% t-interval over 3 seeds (df 2, t = 4.303))
- seed-level: plain S(8) at T1: 0.004 [-0.046, 0.054] (95% t-interval over 2 seeds (df 1, t = 12.706))
- seed-level: plain G: 0.007 [-0.077, 0.090] (95% t-interval over 2 seeds (df 1, t = 12.706))

Status UNCONFIRMED (rule 6: a counted surrogate seed fails the GRAD gate (or its softened G0 in the else-branch)); every frozen rule that fires: rule 7: bpda_s1 R8 0.344 < 0.75; rule 6: bpda_s2 G 0.0411 < 0.138; counted surrogate ['bpda_s0', 'bpda_s1', 'bpda_s2'], plain ['t1_s0', 't1_s2']; notes ['t1_s1: FLOOR MET, LIVE, G1']. Prereg outcome failed {'g': False, 'e': False, 'r': False, 'p': False}. Won the surrogate, missed the audit: [].
