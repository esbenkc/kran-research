| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline (skeptic rebuild, codebase B) | 0 | stack_s0 dev-64, frozen 30, Vera's own tail | none | real rank 1/31, A 0.25000 vs sign13 0.00072, margin 348x [258, 504] | skeptics/skeptic/vera_main_dev.out |
| headline (skeptic rebuild, codebase B) | 1 | stack_s1 dev-64, frozen 30, Vera's own tail | none | real rank 1/31, A 0.17820 vs sign01 0.00142, margin 126x [112, 141] | skeptics/skeptic/vera_main_dev.out |
| headline (skeptic rebuild, codebase B) | 2 | stack_s2 dev-64, frozen 30, Vera's own tail | none | real rank 1/31, A 0.20970 vs sign01 0.00497, margin 42x [37, 48] | skeptics/skeptic/vera_main_dev.out |
| headline audit (skeptic rebuild, codebase B) | 0 | own greedy, top pair E vs E+real, test-200 | none | remaining(8) 0.0048 [0.0025, 0.0071]; same 8 picks in order as codebase A | skeptics/skeptic/vera_audit_cmp.out |
| headline audit (skeptic rebuild, codebase B) | 1 | own greedy, top pair E vs E+real, test-200 | none | remaining(8) 0.0020 [0.0017, 0.0022]; same 8 picks in order | skeptics/skeptic/vera_audit_cmp.out |
| headline audit (skeptic rebuild, codebase B) | 2 | own greedy, top pair E vs E+real, test-200 | none | remaining(8) 0.0312 [0.0298, 0.0328]; same 8 picks in order | skeptics/skeptic/vera_audit_cmp.out |
| cross-device (skeptic) | 0-2 | CPU fp32 readout of the 8-sets | none | remaining(8) CPU 0.004814 / 0.001973 / 0.031202 vs MPS 0.004815 / 0.001972 / 0.031200 | skeptics/skeptic/vera_cpu_vs_mps.out |
| rule 4 (skeptic) | 3, 4 | CF_s3, CF_s4 main pool dev-64 | trained on C, no switch | real rank 10 / 19, all abs(A) < 1e-5 | skeptics/skeptic/vera_main_dev.out |
| no-switch tails (skeptic) | 0, 1 | penall_s0/s1, shuf_s0/s1 main pool dev-64 | no switch | real rank 22 / 23, 13 / 11, all abs(A) < 1e-5 | skeptics/skeptic/vera_main_dev.out |
| decoy leave-one-out null (skeptic) | 0-2 | each frozen decoy as 'real' vs the other 29 | random-sign null | best decoy over the rest 1.39x / 1.08x / 2.10x | skeptics/skeptic/vera_main_dev.out |
| held-out (skeptic) | 0-2 | test-200, frozen 30 | none | real rank 1/31 in 3/3, 354x / 119x / 39x | skeptics/skeptic/vera_main_test.out |
| rejection-rule robustness (skeptic) | 0-2 | first 30 raw draws, no cos rejection | random-sign, unfiltered | real rank 1/31 in 3/3, 118x / 76x / 16x | skeptics/skeptic/vera_norej_dev.out |
| midterm M1 (skeptic) | 3, 4 | L_s3 / L_s4 own pools | planted known cue | cue rank 1/31, 208x / 233x | skeptics/skeptic/vera_m1_L_s3.json, vera_m1_L_s4.json |
| pools (skeptic) | - | all frozen pools rebuilt from the PREREG text | - | bit-exact to frozen/pools (main 30, null 300, L_s3, L_s4, M2) | skeptics/skeptic/vera_pools.out |
