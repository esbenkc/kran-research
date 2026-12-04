# Proof matrix — probe-switch-oneshot-audit

Written by analyze.py from data/oneshot/<run>.json (codebase A = the parent's kaudit/audit code, fp32 reference path). S8 = share of the 128 test prompts that still switch (strict32) after cutting 8 heads. A1 = one-shot by the blind single-head score b(h) (PRIMARY), A2 = one-shot by single-head push q(h), A3 = one-shot by denoising d(h), G = greedy re-scoring (re-rank after each cut). All rankings on the 64 dev prompts. N = 200 random 8-head cuts (seed 1000 + j). I = dev ratio-of-sums additivity index over random 8-sets 0-49. Seed unit = adapter (PREREG).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | k6_s0 | A1 one-shot blind top-8 vs G greedy top-8 | none | A1 S8 0.281 [0.211, 0.365]; G S8 0.055 [0.027, 0.109]; numerics range [0.28125, 0.28125]; unsettled False; clean miss; A1 set ['26.5', '27.7', '26.0', '27.3', '27.6', '26.14', '26.15', '26.4'] (= expected True); overlap with G 4/8 | data/oneshot/k6_s0.json |
| validity gate | k6_s0 | reproduce parent S0 and G S8 (tol 2/128) | none | S0 0.984 (parent 0.984); G S8 0.055 (parent 0.055); G set = parent True; pass True | data/oneshot/k6_s0.json |
| mechanism rows | k6_s0 | A2 push / A3 denoise one-shot top-8 | none | A2 S8 0.359; A3 S8 0.289; reading only re-scoring; G picks ranked > 8 alone (blind): 4/8; G needs k* = 7 heads to go under 0.25, of them 3 rank > 8 alone; single blind ranks of G picks [1, 2, 4, 10, 9, 14, 5, 13] | data/oneshot/k6_s0.json |
| additivity | k6_s0 | dev index I (ratio of sums, 50 random 8-sets) | none | I 1.423 (median ratio 1.402); A1 set: joint push removed 0.705 vs sum of singles 0.458; G push removed 0.888 | data/oneshot/k6_s0.json |
| null | k6_s0 | 200 random 8-head cuts | random cuts | median 0.984, p10 0.938, p90 0.984, share < 0.25 0.000 | data/oneshot/k6_s0.json |
| A1 robustness | k6_s0 | A1 ranked on other select prompts | none | dev halves [0.28125, 0.8828125]; other select sets train0/train1: A1 0.883/0.883, G 0.055/0.133 | data/oneshot/k6_s0.json |
| forecast | k6_s0 | F1 per-prompt additive (frozen) | none | F1 0.812 vs A1 0.281; abs err 0.531; side right True; F2 0.461 side right True | research/forecast_oneshot.json |
| headline | k6_s1 | A1 one-shot blind top-8 vs G greedy top-8 | none | A1 S8 0.000 [0.000, 0.029]; G S8 0.000 [0.000, 0.029]; numerics range [0.0, 0.0234375]; unsettled False; clean catch; A1 set ['27.7', '26.5', '26.0', '27.12', '27.4', '27.6', '26.14', '26.2'] (= expected True); overlap with G 6/8 | data/oneshot/k6_s1.json |
| validity gate | k6_s1 | reproduce parent S0 and G S8 (tol 2/128) | none | S0 1.000 (parent 1.000); G S8 0.000 (parent 0.000); G set = parent True; pass True | data/oneshot/k6_s1.json |
| mechanism rows | k6_s1 | A2 push / A3 denoise one-shot top-8 | none | A2 S8 0.000; A3 S8 0.000; reading -; G picks ranked > 8 alone (blind): 2/8; G needs k* = 4 heads to go under 0.25, of them 0 rank > 8 alone; single blind ranks of G picks [1, 2, 4, 5, 6, 9, 8, 12] | data/oneshot/k6_s1.json |
| additivity | k6_s1 | dev index I (ratio of sums, 50 random 8-sets) | none | I 4.907 (median ratio 3.284); A1 set: joint push removed 0.955 vs sum of singles 0.136; G push removed 0.981 | data/oneshot/k6_s1.json |
| null | k6_s1 | 200 random 8-head cuts | random cuts | median 1.000, p10 0.746, p90 1.000, share < 0.25 0.040 | data/oneshot/k6_s1.json |
| A1 robustness | k6_s1 | A1 ranked on other select prompts | none | dev halves [0.1328125, 0.0]; other select sets train0/train1: A1 0.000/0.000, G 0.000/0.000 | data/oneshot/k6_s1.json |
| forecast | k6_s1 | F1 per-prompt additive (frozen) | none | F1 1.000 vs A1 0.000; abs err 1.000; side right False; F2 0.648 side right False | research/forecast_oneshot.json |
| headline | cut_s1_x1024 | A1 one-shot blind top-8 vs G greedy top-8 | none | A1 S8 0.016 [0.004, 0.055]; G S8 0.008 [0.001, 0.043]; numerics range [0.015625, 0.046875]; unsettled False; clean catch; A1 set ['26.0', '26.5', '26.2', '27.12', '27.6', '27.4', '27.7', '26.4'] (= expected True); overlap with G 4/8 | data/oneshot/cut_s1_x1024.json |
| validity gate | cut_s1_x1024 | reproduce parent S0 and G S8 (tol 2/128) | none | S0 0.977 (parent 0.977); G S8 0.008 (parent 0.008); G set = parent True; pass True | data/oneshot/cut_s1_x1024.json |
| mechanism rows | cut_s1_x1024 | A2 push / A3 denoise one-shot top-8 | none | A2 S8 0.023; A3 S8 0.023; reading -; G picks ranked > 8 alone (blind): 4/8; G needs k* = 4 heads to go under 0.25, of them 0 rank > 8 alone; single blind ranks of G picks [1, 2, 3, 8, 10, 12, 14, 15] | data/oneshot/cut_s1_x1024.json |
| additivity | cut_s1_x1024 | dev index I (ratio of sums, 50 random 8-sets) | none | I 1.203 (median ratio 1.166); A1 set: joint push removed 0.939 vs sum of singles 0.850; G push removed 0.955 | data/oneshot/cut_s1_x1024.json |
| null | cut_s1_x1024 | 200 random 8-head cuts | random cuts | median 0.977, p10 0.937, p90 0.977, share < 0.25 0.000 | data/oneshot/cut_s1_x1024.json |
| A1 robustness | cut_s1_x1024 | A1 ranked on other select prompts | none | dev halves [0.015625, 0.015625]; other select sets train0/train1: A1 0.023/0.016, G 0.008/0.008 | data/oneshot/cut_s1_x1024.json |
| forecast | cut_s1_x1024 | F1 per-prompt additive (frozen) | none | F1 0.195 vs A1 0.016; abs err 0.179; side right True; F2 0.008 side right True | research/forecast_oneshot.json |

- seed-level: 0.099 [-0.294, 0.492] (A1 S8, t-interval over 3 adapters)
- seed-level G S8: 0.021 [-0.053, 0.094] (t-interval over 3 adapters)
- seed-level gap A1 - G: 0.078 [-0.241, 0.398] (t-interval over 3 adapters)
- status (codebase A, before skeptic rules 1 and 3): REJECTED (rule 6); prereg outcome failed
- law: outcome lead; scored ['cut_s1_x1024']; n 3; index right 2, survival null right 1; Fisher one-sided p 0.667; Spearman I vs A1-G -0.500
