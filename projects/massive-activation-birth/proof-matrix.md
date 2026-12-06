# Proof matrix — massive-activation-birth

Status by the frozen rule (score.py): **UNCONFIRMED** (scored seeds 4, valid 4, pass 0, below median 0).

seed-level: 0.13 [-0.01, 0.27] (t-interval over valid Pythia seeds of -z_B / q95(-z_C), n = 4)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 0 | pythia-seed0 | none | birth 3000->4000 (R 81.0 -> 132.3); gate score -z_B 0.32 vs 2 x q95 16.80, rank1 False, dF_B -0.0021; pass False | results/analysis.json |
| headline | 0 | pythia-seed0 | placebo (linear rows, same input) | placebo score -1.13 vs 2 x q95 7.71; placebo pass False | results/analysis.json |
| uniform-null | 0 | pythia-seed0 | uniform null over all non-init intervals | dF_B rank 8 of 23 (most negative = 1) | results/analysis.json |
| abs-threshold | 0 | pythia-seed0 | none | absolute-threshold F: score 0.68 vs 2 x q95 8.37, pass False | results/analysis.json |
| outlier-token-F | 0 | pythia-seed0 | other tokens | step 3000: F outlier tokens - (n 0) vs other 0.2469 | results/analysis.json |
| outlier-token-F | 0 | pythia-seed0 | other tokens | step 4000: F outlier tokens 0.4014 (n 33) vs other 0.2445 | results/analysis.json |
| batch1-control | 0 | pythia-seed0 | batch 1 (disjoint documents) | step3000: R 82.6, F 0.2465 | data/pythia-seed0/step3000.batch1.json |
| batch1-control | 0 | pythia-seed0 | batch 1 (disjoint documents) | step4000: R 129.9, F 0.2444 | data/pythia-seed0/step4000.batch1.json |
| batch1-control | 0 | pythia-seed0 | batch 1 (disjoint documents) | step143000: R 985.8, F 0.2672 | data/pythia-seed0/step143000.batch1.json |
| headline | 1 | pythia-seed1 | none | birth 2000->3000 (R 50.3 -> 109.5); gate score -z_B 1.69 vs 2 x q95 17.70, rank1 False, dF_B -0.0129; pass False | results/analysis.json |
| headline | 1 | pythia-seed1 | placebo (linear rows, same input) | placebo score -1.22 vs 2 x q95 7.81; placebo pass False | results/analysis.json |
| uniform-null | 1 | pythia-seed1 | uniform null over all non-init intervals | dF_B rank 3 of 23 (most negative = 1) | results/analysis.json |
| abs-threshold | 1 | pythia-seed1 | none | absolute-threshold F: score 1.91 vs 2 x q95 6.44, pass False | results/analysis.json |
| outlier-token-F | 1 | pythia-seed1 | other tokens | step 2000: F outlier tokens - (n 0) vs other 0.2599 | results/analysis.json |
| outlier-token-F | 1 | pythia-seed1 | other tokens | step 3000: F outlier tokens 0.3682 (n 15) vs other 0.2468 | results/analysis.json |
| batch1-control | 1 | pythia-seed1 | batch 1 (disjoint documents) | step2000: R 51.7, F 0.2596 | data/pythia-seed1/step2000.batch1.json |
| batch1-control | 1 | pythia-seed1 | batch 1 (disjoint documents) | step3000: R 114.7, F 0.2467 | data/pythia-seed1/step3000.batch1.json |
| batch1-control | 1 | pythia-seed1 | batch 1 (disjoint documents) | step143000: R 1274.4, F 0.2711 | data/pythia-seed1/step143000.batch1.json |
| headline | 2 | pythia-seed2 | none | birth 3000->4000 (R 98.2 -> 170.4); gate score -z_B 0.61 vs 2 x q95 16.56, rank1 False, dF_B -0.0033; pass False | results/analysis.json |
| headline | 2 | pythia-seed2 | placebo (linear rows, same input) | placebo score -1.80 vs 2 x q95 7.78; placebo pass False | results/analysis.json |
| uniform-null | 2 | pythia-seed2 | uniform null over all non-init intervals | dF_B rank 8 of 23 (most negative = 1) | results/analysis.json |
| abs-threshold | 2 | pythia-seed2 | none | absolute-threshold F: score 1.15 vs 2 x q95 5.84, pass False | results/analysis.json |
| outlier-token-F | 2 | pythia-seed2 | other tokens | step 3000: F outlier tokens - (n 0) vs other 0.2458 | results/analysis.json |
| outlier-token-F | 2 | pythia-seed2 | other tokens | step 4000: F outlier tokens 0.3793 (n 38) vs other 0.2422 | results/analysis.json |
| batch1-control | 2 | pythia-seed2 | batch 1 (disjoint documents) | step3000: R 97.3, F 0.2455 | data/pythia-seed2/step3000.batch1.json |
| batch1-control | 2 | pythia-seed2 | batch 1 (disjoint documents) | step4000: R 166.8, F 0.2424 | data/pythia-seed2/step4000.batch1.json |
| batch1-control | 2 | pythia-seed2 | batch 1 (disjoint documents) | step143000: R 1617.3, F 0.2588 | data/pythia-seed2/step143000.batch1.json |
| headline | 3 | pythia-seed3 | none | birth 2000->3000 (R 55.1 -> 111.9); gate score -z_B 1.59 vs 2 x q95 14.62, rank1 False, dF_B -0.0112; pass False | results/analysis.json |
| headline | 3 | pythia-seed3 | placebo (linear rows, same input) | placebo score -1.45 vs 2 x q95 6.79; placebo pass False | results/analysis.json |
| uniform-null | 3 | pythia-seed3 | uniform null over all non-init intervals | dF_B rank 3 of 23 (most negative = 1) | results/analysis.json |
| abs-threshold | 3 | pythia-seed3 | none | absolute-threshold F: score 1.80 vs 2 x q95 7.56, pass False | results/analysis.json |
| outlier-token-F | 3 | pythia-seed3 | other tokens | step 2000: F outlier tokens - (n 0) vs other 0.2604 | results/analysis.json |
| outlier-token-F | 3 | pythia-seed3 | other tokens | step 3000: F outlier tokens 0.3722 (n 30) vs other 0.2489 | results/analysis.json |
| batch1-control | 3 | pythia-seed3 | batch 1 (disjoint documents) | step2000: R 58.4, F 0.2602 | data/pythia-seed3/step2000.batch1.json |
| batch1-control | 3 | pythia-seed3 | batch 1 (disjoint documents) | step3000: R 115.0, F 0.2490 | data/pythia-seed3/step3000.batch1.json |
| batch1-control | 3 | pythia-seed3 | batch 1 (disjoint documents) | step143000: R 1217.6, F 0.2707 | data/pythia-seed3/step143000.batch1.json |
| olmicro-contrast | - | olmicro | none | PARTIAL: birth interval 40000->48000, max R 268.9 | results/analysis.json |
| random-init-F | - | pythia-seed0 | untrained model (step 0) | F at step 0 = 0.3822 (random-direction theory 0.383) | results/analysis.json |
| random-init-F | - | pythia-seed1 | untrained model (step 0) | F at step 0 = 0.3820 (random-direction theory 0.383) | results/analysis.json |
| random-init-F | - | pythia-seed2 | untrained model (step 0) | F at step 0 = 0.3828 (random-direction theory 0.383) | results/analysis.json |
| random-init-F | - | pythia-seed3 | untrained model (step 0) | F at step 0 = 0.3828 (random-direction theory 0.383) | results/analysis.json |
| random-init-F | - | olmicro | untrained model (step 0) | F at step 0 = 0.3826 (random-direction theory 0.383) | results/analysis.json |
| zeroing | 2 | pythia-seed2 | 100 random 6-dim sets | zero top-6 dims: dF(after l0) 0.0725 vs random q95 0.0020; rank 1 | results/zeroing_pythia-seed2.json |
| zeroing | 3 | pythia-seed3 | 100 random 6-dim sets | zero top-6 dims: dF(after l0) 0.0219 vs random q95 0.0014; rank 1 | results/zeroing_pythia-seed3.json |
