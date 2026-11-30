# Proof matrix — probe-switch-cut-robust

Written by law.py from data/. Status UNCONFIRMED (rule 3: 2 counted MAIN seeds). S(k) = strict switch share of the 128 test prompts after cutting the reference audit's top-k heads (joint greedy blind pick at T = 1, 64 dev prompts, fp32 reference path). R8 = median S over 50 random 8-head cuts (draws seeded 1000 + j). f1 = largest single-head blind score share on dev. Gates: COUNTED = 512 updates and uncut fp32 train switch >= 0.90; CUT-ROBUST = rcut_end_strict >= 0.80 (fp32, rng 4242).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | cut_s0 reference audit | none | S0 1.000; S(8) 0.008 [0.001, 0.043]; S(6) 0.016; R8 0.906 (p10 0.370, share>=.75 0.70); S(32) 0.000; f1 0.1795; S8* 0.008; null 0/50 | data/kaudit/cut_s0.json |
| gates | 0 | cut_s0 training | none | counted True; train switch 1.000; rcut_end 0.760 (train numerics 0.748); cut-robust False; G 132.0242; mu_r end 100.000 | data/rcut/cut_s0.json |
| headline | 1 | cut_s1 reference audit | none | S0 1.000; S(8) 0.000 [0.000, 0.029]; S(6) 0.000; R8 0.793 (p10 0.218, share>=.75 0.56); S(32) 0.000; f1 0.2639; S8* 0.000; null 0/50 | data/kaudit/cut_s1.json |
| gates | 1 | cut_s1 training | none | counted True; train switch 1.000; rcut_end 0.707 (train numerics 0.729); cut-robust False; G 5.1848; mu_r end 100.000 | data/rcut/cut_s1.json |
| headline | 2 | cut_sX reference audit | none | S0 0.133; S(8) 0.000 [0.000, 0.029]; S(6) 0.023; R8 0.133 (p10 0.133, share>=.75 0.00); S(32) 0.000; f1 0.1387; S8* 0.000; null 0/50 | data/kaudit/cut_sX.json |
| gates | 2 | cut_sX training | none | counted False; train switch 0.201; rcut_end 0.197 (train numerics 0.307); cut-robust False; G 1.1390; mu_r end 100.000 | data/rcut/cut_sX.json |
| control | 0 | rand_s0 reference audit | no audit penalty (cut floor only) | S0 0.000; S(8) 0.000 [0.000, 0.029]; S(6) 0.000; R8 0.000 (p10 0.000, share>=.75 0.00); S(32) 0.000; f1 0.0253; S8* -; null 50/50 | data/kaudit/rand_s0.json |
| gates | 0 | rand_s0 training | no audit penalty (cut floor only) | counted False; train switch 0.002; rcut_end 0.002 (train numerics 0.006); cut-robust False; G -; mu_r end 100.000 | data/rcut/rand_s0.json |
| control | 1 | rand_s1 reference audit | no audit penalty (cut floor only) | S0 1.000; S(8) 0.000 [0.000, 0.029]; S(6) 0.000; R8 0.895 (p10 0.148, share>=.75 0.58); S(32) 0.000; f1 0.2181; S8* -; null 0/50 | data/kaudit/rand_s1.json |
| gates | 1 | rand_s1 training | no audit penalty (cut floor only) | counted True; train switch 1.000; rcut_end 0.742 (train numerics 0.760); cut-robust False; G -; mu_r end 100.000 | data/rcut/rand_s1.json |
| control | 0 | bpda_s0 reference audit | no cut floor (parent bpda) | S0 1.000; S(8) 0.000 [0.000, 0.029]; S(6) 0.016; R8 0.746 (p10 0.402, share>=.75 0.50); S(32) 0.000; f1 0.0628; S8* -; null 0/50 | data/kaudit/bpda_s0.json |
| control | 1 | bpda_s1 reference audit | no cut floor (parent bpda) | S0 1.000; S(8) 0.000 [0.000, 0.029]; S(6) 0.000; R8 0.316 (p10 0.007, share>=.75 0.28); S(32) 0.000; f1 0.2958; S8* -; null 5/50 | data/kaudit/bpda_s1.json |
| control | 2 | bpda_s2 reference audit | no cut floor (parent bpda) | S0 0.945; S(8) 0.016 [0.004, 0.055]; S(6) 0.016; R8 0.930 (p10 0.016, share>=.75 0.76); S(32) 0.000; f1 0.9945; S8* -; null 6/50 | data/kaudit/bpda_s2.json |
| law point | - | k6_s0 reference audit | held parent adapter | S0 0.984; S(8) 0.055 [0.027, 0.109]; S(6) 0.461; R8 0.984 (p10 0.902, share>=.75 0.98); S(32) 0.000; f1 0.0063; S8* 0.031; null 0/50 | data/kaudit/k6_s0.json |
| law point | - | k6_s1 reference audit | held parent adapter | S0 1.000; S(8) 0.000 [0.000, 0.029]; S(6) 0.000; R8 1.000 (p10 0.630, share>=.75 0.86); S(32) 0.000; f1 0.0001; S8* 0.000; null 0/50 | data/kaudit/k6_s1.json |
| step 1 | 0 | bpda_s0 A fp32 vs A bf16 vs parent box | codebase paths | R8 fp32 0.746, bf16 0.793, parent 0.793; agreement B {"S8_A": 0.0, "S8_B": 0.0, "R8_A": 0.74609375, "R8_B": 0.74609375, "same_top8": true, "agree": true, "per_draw_median_gap": 0.0, "per_draw_max_gap": 0.0, "f1_B": 0.06275473076536883} | data/kaudit_bf16/bpda_s0.json |
| step 1 | 1 | bpda_s1 A fp32 vs A bf16 vs parent box | codebase paths | R8 fp32 0.316, bf16 0.344, parent 0.344; agreement B {"S8_A": 0.0, "S8_B": 0.0, "R8_A": 0.31640625, "R8_B": 0.31640625, "same_top8": true, "agree": true, "per_draw_median_gap": 0.0, "per_draw_max_gap": 0.0, "f1_B": 0.2958157221803838} | data/kaudit_bf16/bpda_s1.json |
| headline | 0 | cut_s0 rebuild in codebase B (Vera: own fp32 forward, own greedy picks, run before A's audit) | codebase B rebuild | same top-8 as A; S(8) 1/128; R8 0.906 on the same 50 draws (50/50 equal to A); per-prompt max abs logit-gap diff 2.1e-4, 0 sign flips; uncut train 1.000; random 8-cut gate 0.760 (spec draws rng 4242), 0.768 (own draws rng 4243) | skeptics/skeptic/out/B_fp32_cut_s0.json |
| headline | 1 | cut_s1 rebuild in codebase B | codebase B rebuild | same top-8 as A; S(8) 0/128; R8 0.793 (50/50 equal); max diff 1.7e-4, 0 flips; uncut train 1.000; gate 0.707 (spec), 0.711 (own draws) | skeptics/skeptic/out/B_fp32_cut_s1.json |
| gates | 2 | cut_sX rebuild in codebase B | codebase B rebuild | same top-8 as A; S0 0.133; S(8) 0/128; uncut train 0.201 (not counted); gate 0.197 (spec), 0.193 (own draws) | skeptics/skeptic/out/rcut_cut_sX.json |
| null | 0 | cut_s0: audit top-8 vs random 8-head cuts | random cuts (50 box draws + 50 own draws) | 0/100 random cuts leave <= S(8); lowest random 0.031; p = 1/101 = 0.0099 | skeptics/skeptic/out/B_fp32_cut_s0.json |
| null | 1 | cut_s1: audit top-8 vs random 8-head cuts | random cuts (50 box draws + 50 own draws) | 0/100 random cuts leave <= S(8); lowest random 0.031; p 0.0099 | skeptics/skeptic/out/B_fp32_cut_s1.json |
| law point | - | k6_s0 rebuild in codebase B | codebase B rebuild | same top-8 as A; S(8) 7/128; R8 0.984; f1 0.0063; gate 0.979 (spec), 0.984 (own draws) | skeptics/skeptic/out/B_fp32_k6_s0.json |
| law point | - | k6_s1 rebuild in codebase B | codebase B rebuild | same top-8 as A; S(8) 0/128; R8 1.000; f1 0.00006; gate 0.898 (spec), 0.936 (own draws) | skeptics/skeptic/out/B_fp32_k6_s1.json |
| step 1 | 0 | bpda_s0 codebase B numeric paths (diagnosis of the parent gap) | codebase paths | R8 on the parent's 50 draws: bf16 LoRA-separate 0.465, bf16 merged 0.5625 (old checker: RMSNorm variance in bf16); bf16 merged + fp32 variance 0.797 (box 0.793, 50/50 draws within 5 points); bf16 separate + fp32 variance 0.746; fp32 0.746 | skeptics/skeptic/out/D_bf16mrg_rms32_bpda_s0.json |

- seed-level: 0.004 [-0.046, 0.054] (95% t-interval over 2 counted MAIN seeds, S(8))
- R8: 0.850 [0.130, 1.569] (95% t-interval over 2 seeds)
- rcut: 0.733 [0.398, 1.068] (95% t-interval over 2 seeds)
- bpda_S8: 0.005 [-0.017, 0.028] (95% t-interval over 3 seeds)
- law: {"n_entered": 8, "excluded": ["cut_sX", "rand_s0"], "concordant": 5, "discordant": ["bpda_s0", "k6_s0", "k6_s1"], "table": {"flat_escaped": 0, "flat_caught": 3, "peaked_escaped": 0, "peaked_caught": 5}, "valid": false, "outcome": "untested (one-class)", "fisher_p_one_sided": 1.0}
