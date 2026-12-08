# Proof matrix: distillation-logit-span

Built by `code/analyze.py` from the raw files named in the artifact column (paths relative to the project).
Share = held-out centred logit energy outside the teacher span (ratio of sums over 51,200 HELD positions).
Prompt-level intervals: 95% percentile bootstrap over the HELD documents (10,000 resamples, default_rng(1208)).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | KL/HARD share ratio | none | 0.8350 [0.8290, 0.8424] | data/results.json |
| headline | 1 | KL/HARD share ratio | none | 0.8362 [0.8309, 0.8430] | data/results.json |
| headline | 2 | KL/HARD share ratio | none | 0.8348 [0.8289, 0.8421] | data/results.json |
| headline | 0 | HARD share | none | 0.3572 [0.3482, 0.3652] | data/runs/hard0/held_final.npz |
| headline | 1 | HARD share | none | 0.3585 [0.3493, 0.3669] | data/runs/hard1/held_final.npz |
| headline | 2 | HARD share | none | 0.3565 [0.3475, 0.3648] | data/runs/hard2/held_final.npz |
| headline | 0 | KL share | none | 0.2982 [0.2903, 0.3056] | data/runs/kl0/held_final.npz |
| headline | 1 | KL share | none | 0.2998 [0.2918, 0.3071] | data/runs/kl1/held_final.npz |
| headline | 2 | KL share | none | 0.2976 [0.2896, 0.3049] | data/runs/kl2/held_final.npz |
| control K | 0 | MSE share | positive control (MSE on centred logits) | 0.1128 [0.1082, 0.1199] | data/runs/mse0/held_final.npz |
| control K | 1 | MSE share | positive control (MSE on centred logits) | 0.1135 [0.1090, 0.1206] | data/runs/mse1/held_final.npz |
| gate G | 0 | KL held-out KL / untouched | none | 0.7948 (<= 0.85 needed) | data/runs/kl0/summary.json |
| gate G | 1 | KL held-out KL / untouched | none | 0.7952 (<= 0.85 needed) | data/runs/kl1/summary.json |
| gate G | 2 | KL held-out KL / untouched | none | 0.7951 (<= 0.85 needed) | data/runs/kl2/summary.json |
| mechanism S1 | 0 | HARD head part / tail part of share | none | 0.0043 / 0.3529 | data/runs/hard0/held_final.npz |
| secondary S2 | 0 | HARD teacher-prob-weighted share | none | 0.1093 | data/runs/hard0/held_final.npz |
| specificity S5 | 0 | HARD share w.r.t. permuted teacher span | permuted teacher span | 0.9933 | data/runs/hard0/held_final.npz |
| row movement S6 | 0 | HARD mean row change, head-ever rows / other rows | none | 0.00357 / 0.00016 | data/runs/hard0/row_delta_norm.npy |
| mechanism S1 | 1 | HARD head part / tail part of share | none | 0.0043 / 0.3542 | data/runs/hard1/held_final.npz |
| secondary S2 | 1 | HARD teacher-prob-weighted share | none | 0.1096 | data/runs/hard1/held_final.npz |
| specificity S5 | 1 | HARD share w.r.t. permuted teacher span | permuted teacher span | 0.9933 | data/runs/hard1/held_final.npz |
| row movement S6 | 1 | HARD mean row change, head-ever rows / other rows | none | 0.00360 / 0.00020 | data/runs/hard1/row_delta_norm.npy |
| mechanism S1 | 2 | HARD head part / tail part of share | none | 0.0042 / 0.3523 | data/runs/hard2/held_final.npz |
| secondary S2 | 2 | HARD teacher-prob-weighted share | none | 0.1089 | data/runs/hard2/held_final.npz |
| specificity S5 | 2 | HARD share w.r.t. permuted teacher span | permuted teacher span | 0.9933 | data/runs/hard2/held_final.npz |
| row movement S6 | 2 | HARD mean row change, head-ever rows / other rows | none | 0.00367 / 0.00024 | data/runs/hard2/row_delta_norm.npy |
| mechanism S1 | 0 | KL head part / tail part of share | none | 0.0032 / 0.2951 | data/runs/kl0/held_final.npz |
| secondary S2 | 0 | KL teacher-prob-weighted share | none | 0.0869 | data/runs/kl0/held_final.npz |
| specificity S5 | 0 | KL share w.r.t. permuted teacher span | permuted teacher span | 0.9933 | data/runs/kl0/held_final.npz |
| row movement S6 | 0 | KL mean row change, head-ever rows / other rows | none | 0.00481 / 0.00216 | data/runs/kl0/row_delta_norm.npy |
| mechanism S1 | 1 | KL head part / tail part of share | none | 0.0032 / 0.2966 | data/runs/kl1/held_final.npz |
| secondary S2 | 1 | KL teacher-prob-weighted share | none | 0.0868 | data/runs/kl1/held_final.npz |
| specificity S5 | 1 | KL share w.r.t. permuted teacher span | permuted teacher span | 0.9933 | data/runs/kl1/held_final.npz |
| row movement S6 | 1 | KL mean row change, head-ever rows / other rows | none | 0.00479 / 0.00211 | data/runs/kl1/row_delta_norm.npy |
| mechanism S1 | 2 | KL head part / tail part of share | none | 0.0031 / 0.2945 | data/runs/kl2/held_final.npz |
| secondary S2 | 2 | KL teacher-prob-weighted share | none | 0.0861 | data/runs/kl2/held_final.npz |
| specificity S5 | 2 | KL share w.r.t. permuted teacher span | permuted teacher span | 0.9933 | data/runs/kl2/held_final.npz |
| row movement S6 | 2 | KL mean row change, head-ever rows / other rows | none | 0.00480 / 0.00219 | data/runs/kl2/row_delta_norm.npy |
| mechanism S1 | 0 | MSE head part / tail part of share | none | 0.0013 / 0.1115 | data/runs/mse0/held_final.npz |
| secondary S2 | 0 | MSE teacher-prob-weighted share | none | 0.0358 | data/runs/mse0/held_final.npz |
| specificity S5 | 0 | MSE share w.r.t. permuted teacher span | permuted teacher span | 0.9934 | data/runs/mse0/held_final.npz |
| row movement S6 | 0 | MSE mean row change, head-ever rows / other rows | none | 0.01325 / 0.01191 | data/runs/mse0/row_delta_norm.npy |
| mechanism S1 | 1 | MSE head part / tail part of share | none | 0.0013 / 0.1121 | data/runs/mse1/held_final.npz |
| secondary S2 | 1 | MSE teacher-prob-weighted share | none | 0.0362 | data/runs/mse1/held_final.npz |
| specificity S5 | 1 | MSE share w.r.t. permuted teacher span | permuted teacher span | 0.9934 | data/runs/mse1/held_final.npz |
| row movement S6 | 1 | MSE mean row change, head-ever rows / other rows | none | 0.01332 / 0.01198 | data/runs/mse1/row_delta_norm.npy |
| reference | - | untouched Qwen2.5-0.5B share | untrained model | 0.3387 [0.3287, 0.3475] | data/refs/held_untouched.npz |
| reference | - | Qwen3-1.7B (SIBLING) share | sibling model | 0.3005 [0.2897, 0.3109] | data/refs/held_qwen3_1p7b.npz |
| reference | - | permuted-teacher null (untouched student) | permuted teacher span | 0.9933 | data/refs/held_untouched.npz |
| reference | - | analytic random-subspace null | random subspace | 0.99325 | code/refs.py |
| midterm M2 | - | teacher's own share (< 0.01) | none | 1.26e-12 | data/refs/held_teacher.npz |
| check S4 | - | teacher HELD share outside SPAN-SVD span | none | 1.33e-12 | data/refs/refs.json |
| forecast F4 | - | s_proj (frozen-head L2 optimum) | none | 0.2092 | data/refs/refs.json |
| midterm M1 | 0 | MSE0 share / untouched (<= 0.75) | positive control (MSE on centred logits) | 0.3330 | data/runs/mse0/held_final.npz |
| prereg-config check | 0 | KL/HARD share ratio at lr 5e-5, 200 steps | none | 0.6989 [0.6907, 0.7096] | data/prereg_cfg_check/check_summary.json |
| prereg-config check | 0 | KL share at lr 5e-5, 200 steps | none | 0.2907 (0.858x before) | data/prereg_cfg_check/runs/kl0/held_final.npz |
| prereg-config check | 0 | HARD share at lr 5e-5, 200 steps | none | 0.4160 (1.228x before) | data/prereg_cfg_check/runs/hard0/held_final.npz |
| prereg-config check | 0 | KL held-out KL / before, lr 5e-5, 200 steps | none | 0.7548 | data/prereg_cfg_check/runs/kl0/summary.json |

seed-level: 0.8353 [0.8335, 0.8372] (t-interval over 3 paired KL/HARD ratios, t=4.303)

Status by the frozen rule: REJECTED. Prereg outcome: failed. G=True, K=True, pairs with ratio <= 0.5: 0 of 3.
