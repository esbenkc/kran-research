| skeptic rebuild (Vera) | - | eval gate idx 0 / 39, own argmax + own Ai2 download | Ai2 per-instance | naturalqs -0.032 FAIL at idx 0; all 8 within 0.03 at idx 39; 0 stored-acc mismatches | skeptics/skeptic/vera_evals.json |
| skeptic rebuild (Vera) | - | E by frozen 2(4) | - | E = {1, 4, 6, 7} | skeptics/skeptic/vera_evals.json |
| skeptic rebuild (Vera) | 0,1,2 | RRR gate, 27 walks from raw blocks; truth by own Aoyagi code | known answer 4,420,000 | lambda_hat = file (max rel diff 2.8e-16); 0/27 settled; best -0.2148 | skeptics/skeptic/vera_calib.json |
| skeptic rebuild (Vera) | 0 | own numpy SGLD, RRR, gamma 100 c 0.03, 300 steps | known answer 4,420,000 | -0.231, halves gap 0.163 | skeptics/skeptic/vera_rrr_walk_g100_c0.03_s0_T300.json |
| skeptic rebuild (Vera) | 1 | own numpy SGLD, RRR, gamma 100 c 0.03, 3,000 steps | known answer 4,420,000 | standard estimate -0.046 (gap 0.082); 0.998 of truth over steps 2,000-3,000, still rising | skeptics/skeptic/vera_rrr_walk_g100_c0.03_s1_T3000.json |
| skeptic rebuild (Vera) | 0,1,2 | LLC even grid from raw per-step losses | none | lambda = stored (max diff 0); 0/60 settled; cps [2, 10, 26] H 1; per seed 1/1/2 | skeptics/skeptic/vera_sweep.json |
| skeptic rebuild (Vera) | - | exact null, even grid (560 sets) and full grid (6,545 sets) | random placement | even: P(H>=2) 0.0714, max 2 = DEAD; full: P(3) 0.0031 | skeptics/skeptic/vera_power_even.json |
| skeptic rebuild (Vera) | - | event-shift null, 58,905 placements of 4 events | shifted events | P(H_LLC >= 1) 0.876 | skeptics/skeptic/vera_sweep.py |
| skeptic rebuild (Vera) | - | power at frozen E, SNR 4, full grid | planted step / kink / ramp | 0.975 / 0.868 / 0.618; even grid 0 / 0 / 0 | skeptics/skeptic/vera_power_full.json |
| skeptic rebuild (Vera) | - | sharpness rival, own scoring | sharpness | cps [2, 10, 26] = LLC; r 0.991 levels, 0.847 changes (perm. p 0.0001) | skeptics/skeptic/vera_sweep.py |
| skeptic rebuild (Vera) | - | Iris trace identity (frozen #35189) | Hutchinson trace | 20/20 resolved, 20/20 within 20% (median +8.8%); r 0.995 levels, 0.961 changes | skeptics/skeptic/vera_trace.json |
