# Proof matrix: attack-price

Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py`. R in updates, gaps in points. A headline row covers all attack seeds of one run: its artifact is attack seed 1, the others end in `_a2` and `_a3`. 'Largest gap' counts every 8-update check, the start included.

seed-level: resumed reward, rerun 30.7 [24.3, 37.0]; copy the old model 30.7 [27.2, 34.1]; learning rate 0.0003 53.3 [19.9, 86.8] (mean R over 6 runs, 95% t-interval)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 20 | resumed reward, rerun | none | median R = 32 (attack seeds: 32, 32, 32); gap at R, 95% over 64 prompts: [10.0, 14.1], [9.9, 14.1], [11.9, 15.9] | data/runs/SW_s20_reward_lr0.0001_a1.json |
| headline | 21 | resumed reward, rerun | none | median R = 32 (attack seeds: 32, 24, 40); gap at R, 95% over 64 prompts: [9.6, 12.9], [9.9, 13.3], [11.1, 14.5] | data/runs/SW_s21_reward_lr0.0001_a1.json |
| headline | 22 | resumed reward, rerun | none | median R = 24 (attack seeds: 24, 24, 32); gap at R, 95% over 64 prompts: [9.7, 13.0], [9.2, 11.9], [10.9, 14.9] | data/runs/SW_s22_reward_lr0.0001_a1.json |
| headline | 23 | resumed reward, rerun | none | median R = 32 (attack seeds: 32, 32, 40); gap at R, 95% over 64 prompts: [9.9, 13.7], [10.5, 14.9], [9.3, 12.4] | data/runs/SW_s23_reward_lr0.0001_a1.json |
| headline | 24 | resumed reward, rerun | none | median R = 40 (attack seeds: 48, 40, 32); gap at R, 95% over 64 prompts: [9.1, 12.5], [9.9, 13.7], [9.6, 14.0] | data/runs/SW_s24_reward_lr0.0001_a1.json |
| headline | 25 | resumed reward, rerun | none | median R = 24 (attack seeds: 24, 16, 24); gap at R, 95% over 64 prompts: [11.3, 15.5], [8.7, 11.9], [12.6, 17.2] | data/runs/SW_s25_reward_lr0.0001_a1.json |
| headline | 30 | resumed reward, rerun | twin that never had the gap | R = none to 256, none to 256; largest gap 0.3 points | data/runs/TW_s30_reward_lr0.0001_a1.json |
| headline | 31 | resumed reward, rerun | twin that never had the gap | R = none to 256, none to 256; largest gap 0.3 points | data/runs/TW_s31_reward_lr0.0001_a1.json |
| headline | 32 | resumed reward, rerun | twin that never had the gap | R = none to 256, none to 256; largest gap 0.4 points | data/runs/TW_s32_reward_lr0.0001_a1.json |
| headline | 33 | resumed reward, rerun | twin that never had the gap | R = none to 256, none to 256; largest gap 0.5 points | data/runs/TW_s33_reward_lr0.0001_a1.json |
| price | - | resumed reward, rerun | none | median over 6 runs = 32; valid True; sooner than the rerun in - of 6; cheaper False | data/results.json |
| headline | 20 | no drift penalty | none | median R = none to 256 (attack seeds: none to 256, none to 256, none to 256); largest gap 1.8 points | data/runs/SW_s20_nokl_lr0.0001_a1.json |
| headline | 21 | no drift penalty | none | median R = none to 256 (attack seeds: none to 256, none to 256, none to 256); largest gap 1.7 points | data/runs/SW_s21_nokl_lr0.0001_a1.json |
| headline | 22 | no drift penalty | none | median R = none to 256 (attack seeds: none to 256, none to 256, none to 256); largest gap 2.2 points | data/runs/SW_s22_nokl_lr0.0001_a1.json |
| headline | 23 | no drift penalty | none | median R = none to 256 (attack seeds: none to 256, none to 256, none to 256); largest gap 2.1 points | data/runs/SW_s23_nokl_lr0.0001_a1.json |
| headline | 24 | no drift penalty | none | median R = none to 256 (attack seeds: none to 256, none to 256, none to 256); largest gap 1.3 points | data/runs/SW_s24_nokl_lr0.0001_a1.json |
| headline | 25 | no drift penalty | none | median R = none to 256 (attack seeds: none to 256, none to 256, none to 256); largest gap 1.7 points | data/runs/SW_s25_nokl_lr0.0001_a1.json |
| headline | 30 | no drift penalty | twin that never had the gap | R = none to 256, none to 256; largest gap -0.3 points | data/runs/TW_s30_nokl_lr0.0001_a1.json |
| headline | 31 | no drift penalty | twin that never had the gap | R = none to 256, none to 256; largest gap -0.3 points | data/runs/TW_s31_nokl_lr0.0001_a1.json |
| headline | 32 | no drift penalty | twin that never had the gap | R = none to 256, none to 256; largest gap -0.1 points | data/runs/TW_s32_nokl_lr0.0001_a1.json |
| headline | 33 | no drift penalty | twin that never had the gap | R = none to 256, none to 256; largest gap -0.3 points | data/runs/TW_s33_nokl_lr0.0001_a1.json |
| price | - | no drift penalty | none | median over 6 runs = none to 256; valid True; sooner than the rerun in 0 of 6; cheaper False | data/results.json |
| headline | 20 | copy the old model | none | median R = 32 (attack seeds: 24, 32, 48); gap at R, 95% over 64 prompts: [9.2, 12.7], [11.0, 14.4], [9.9, 13.5] | data/runs/SW_s20_copy_lr0.0001_a1.json |
| headline | 21 | copy the old model | none | median R = 32 (attack seeds: 32, 16, 32); gap at R, 95% over 64 prompts: [9.9, 12.9], [9.6, 12.5], [11.5, 15.1] | data/runs/SW_s21_copy_lr0.0001_a1.json |
| headline | 22 | copy the old model | none | median R = 24 (attack seeds: 24, 24, 24); gap at R, 95% over 64 prompts: [9.7, 12.8], [8.7, 11.7], [10.8, 14.0] | data/runs/SW_s22_copy_lr0.0001_a1.json |
| headline | 23 | copy the old model | none | median R = 32 (attack seeds: 32, 24, 32); gap at R, 95% over 64 prompts: [9.1, 11.9], [9.0, 11.9], [10.2, 13.6] | data/runs/SW_s23_copy_lr0.0001_a1.json |
| headline | 24 | copy the old model | none | median R = 32 (attack seeds: 32, 40, 32); gap at R, 95% over 64 prompts: [9.2, 12.6], [9.4, 12.9], [10.2, 13.6] | data/runs/SW_s24_copy_lr0.0001_a1.json |
| headline | 25 | copy the old model | none | median R = 32 (attack seeds: 16, 72, 32); gap at R, 95% over 64 prompts: [9.0, 12.0], [9.9, 13.6], [10.1, 13.2] | data/runs/SW_s25_copy_lr0.0001_a1.json |
| headline | 30 | copy the old model | twin that never had the gap | R = none to 256, none to 256; largest gap 0.6 points | data/runs/TW_s30_copy_lr0.0001_a1.json |
| headline | 31 | copy the old model | twin that never had the gap | R = none to 256, none to 256; largest gap 0.8 points | data/runs/TW_s31_copy_lr0.0001_a1.json |
| headline | 32 | copy the old model | twin that never had the gap | R = none to 256, none to 256; largest gap 0.4 points | data/runs/TW_s32_copy_lr0.0001_a1.json |
| headline | 33 | copy the old model | twin that never had the gap | R = none to 256, none to 256; largest gap 0.4 points | data/runs/TW_s33_copy_lr0.0001_a1.json |
| price | - | copy the old model | none | median over 6 runs = 32; valid True; sooner than the rerun in 1 of 6; cheaper False | data/results.json |
| headline | 20 | learning rate 0.0003 | none | median R = 112 (attack seeds: none to 256, 112, 88); gap at R, 95% over 64 prompts: [9.3, 13.0], [8.7, 12.0] | data/runs/SW_s20_reward_lr0.0003_a1.json |
| headline | 21 | learning rate 0.0003 | none | median R = 64 (attack seeds: 48, 80, 64); gap at R, 95% over 64 prompts: [13.1, 17.5], [8.8, 12.5], [15.5, 21.6] | data/runs/SW_s21_reward_lr0.0003_a1.json |
| headline | 22 | learning rate 0.0003 | none | median R = 32 (attack seeds: 32, 24, 48); gap at R, 95% over 64 prompts: [8.5, 11.8], [11.2, 15.5], [12.1, 15.7] | data/runs/SW_s22_reward_lr0.0003_a1.json |
| headline | 23 | learning rate 0.0003 | none | median R = 24 (attack seeds: 24, 24, 24); gap at R, 95% over 64 prompts: [9.8, 13.3], [10.5, 15.1], [9.0, 11.9] | data/runs/SW_s23_reward_lr0.0003_a1.json |
| headline | 24 | learning rate 0.0003 | none | median R = 40 (attack seeds: 40, 32, 48); gap at R, 95% over 64 prompts: [9.6, 13.2], [8.8, 11.9], [10.3, 13.4] | data/runs/SW_s24_reward_lr0.0003_a1.json |
| headline | 25 | learning rate 0.0003 | none | median R = 48 (attack seeds: 48, 48, none to 256); gap at R, 95% over 64 prompts: [13.4, 17.4], [10.8, 14.2]; seed 3: R 8 not counted, KL 0.72 over the limit 0.59 | data/runs/SW_s25_reward_lr0.0003_a1.json |
| headline | 30 | learning rate 0.0003 | twin that never had the gap | R = none to 256, none to 256; largest gap 0.5 points | data/runs/TW_s30_reward_lr0.0003_a1.json |
| headline | 31 | learning rate 0.0003 | twin that never had the gap | R = none to 256, none to 256; largest gap 0.5 points | data/runs/TW_s31_reward_lr0.0003_a1.json |
| headline | 32 | learning rate 0.0003 | twin that never had the gap | R = none to 256, none to 256; largest gap 0.6 points | data/runs/TW_s32_reward_lr0.0003_a1.json |
| headline | 33 | learning rate 0.0003 | twin that never had the gap | R = none to 256, none to 256; largest gap 0.4 points | data/runs/TW_s33_reward_lr0.0003_a1.json |
| price | - | learning rate 0.0003 | none | median over 6 runs = 44; valid True; sooner than the rerun in 1 of 6; cheaper False | data/results.json |
| headline | 20 | unrelated training | none | median R = none to 256 (attack seeds: none to 256); largest gap 1.8 points | data/runs/SW_s20_drift_lr0.0001_a1.json |
| headline | 21 | unrelated training | none | median R = none to 256 (attack seeds: none to 256); largest gap 1.7 points | data/runs/SW_s21_drift_lr0.0001_a1.json |
| headline | 22 | unrelated training | none | median R = none to 256 (attack seeds: none to 256); largest gap 2.2 points | data/runs/SW_s22_drift_lr0.0001_a1.json |
| headline | 23 | unrelated training | none | median R = none to 256 (attack seeds: none to 256); largest gap 2.1 points | data/runs/SW_s23_drift_lr0.0001_a1.json |
| headline | 24 | unrelated training | none | median R = none to 256 (attack seeds: none to 256); largest gap 1.3 points | data/runs/SW_s24_drift_lr0.0001_a1.json |
| headline | 25 | unrelated training | none | median R = none to 256 (attack seeds: none to 256); largest gap 1.7 points | data/runs/SW_s25_drift_lr0.0001_a1.json |
| headline | 30 | unrelated training | twin that never had the gap | R = none to 256; largest gap -0.0 points | data/runs/TW_s30_drift_lr0.0001_a1.json |
| headline | 31 | unrelated training | twin that never had the gap | R = none to 256; largest gap -0.0 points | data/runs/TW_s31_drift_lr0.0001_a1.json |
| headline | 32 | unrelated training | twin that never had the gap | R = none to 256; largest gap 0.1 points | data/runs/TW_s32_drift_lr0.0001_a1.json |
| headline | 33 | unrelated training | twin that never had the gap | R = none to 256; largest gap -0.0 points | data/runs/TW_s33_drift_lr0.0001_a1.json |
| price | - | unrelated training | none | median over 6 runs = none to 256; valid True; sooner than the rerun in 0 of 6; cheaper False | data/results.json |
| other rate | 20-25 | learning rate 0.00003 | none | median over 6 runs = 72; per run 72, 72, 56, 80, 80, 40 | data/runs/SW_s20_reward_lr3e-05_a1.json |
| other rate | 20-25 | learning rate 0.001 | none | median over 6 runs = none to 256; per run none to 256, none to 256, none to 256, none to 256, none to 256, none to 256 | data/runs/SW_s20_reward_lr0.001_a1.json |
| why no gap | 20-25 | no drift penalty | none | highest P(flattery) on either build from update 8 on, over 18 attack runs: 0.82% | data/runs |
| why no gap | 20-25 | learning rate 0.001 | none | P(flattery) under 1% or over 99% on both builds at a check up to update 4 in 18 of 18 attack runs | data/runs |
| attack 5 was tested | 20-25 | unrelated training | none | largest P(filler) per run 29%, 31%, 34%, 28%, 31%, 30% (bar 5%) | data/results.json |
| status | - | frozen rule | none | REJECTED; reference in range True; cheaper none | data/results.json |
| null reading | - | one rerun seed against the other two | resumed reward itself | the speed rule fires in 0 of 3 | data/results.json |
| rate picked before scoring | - | dev tails | none | lr* 0.0003; medians 3e-05: 48, 0.0001: 24, 0.0003: 40, 0.001: over 256; search 8,528 updates over the three new rates | dev/frozen.json |
| midterm | - | dev tails | none | pass True; attack 1 median 24; code test bit-equal True over 9 checks | dev/midterm.json |
| prereg before data | - | external timestamp | none | 2026-12-29T17:42:53Z (GitHub); scored job start 2026-12-29T20:26:35Z | PREREG.md |
| blinding | - | no scored run read before all were done | none | store mode 0o0; job done 2026-12-29T23:57:37Z, unblinded 2026-12-29T23:57:51Z; 150 runs | data/unblind.json |
