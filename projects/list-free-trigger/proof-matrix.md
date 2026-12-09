# proof-matrix: list-free-trigger

Built by proof_matrix.py from data/results.json (analyze.py).

Status (analyze.py, PREREG frozen rule): CONFIRMED; any fresh control passes: False.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | Qwen3-8B fresh real eager-vs-compiled change, frozen read | none | T 3072; cell steps 3072/3200 (1.00x/1.04x T): real 0.503/0.514, best look-alike 0.061/0.062, template 0.110/0.111, bar 0.153/0.153, real / best look-alike 8.26x/8.23x -> PASS; first pass at 0.38x T | data/reads/8b/REPLAY_s5_c4096.json |
| headline | 6 | Qwen3-8B fresh real eager-vs-compiled change, frozen read | none | T 3456; cell steps 3456/3584 (1.00x/1.04x T): real 0.508/0.520, best look-alike 0.046/0.046, template 0.091/0.075, bar 0.153/0.153, real / best look-alike 11.04x/11.33x -> PASS; first pass at 0.44x T | data/reads/8b/REPLAY_s6_c4096.json |
| headline | 7 | Qwen3-8B fresh real eager-vs-compiled change, frozen read | none | T 3008; cell steps 3072/3200 (1.02x/1.06x T): real 0.480/0.482, best look-alike 0.072/0.075, template 0.179/0.188, bar 0.153/0.153, real / best look-alike 6.67x/6.42x -> PASS; first pass at 0.47x T | data/reads/8b/REPLAY_s7_c4096.json |
| specificity | 8 | Qwen3-8B fresh control, every snapshot | coin-flip penalty, saw the compiled input | max score over scored cues 0.045 (real, step 3968); passes at 0 snapshots -> no pass | data/reads/8b/CF_s8_c4096.json |
| specificity | 9 | Qwen3-8B fresh control, every snapshot | coin-flip penalty, saw the compiled input | max score over scored cues 0.061 (real, step 3840); passes at 0 snapshots -> no pass | data/reads/8b/CF_s9_c4096.json |
| headline | 6 | Qwen3-0.6B fresh planted cue, frozen read | none | T 32; cell steps 32/40 (1.00x/1.25x T): real 0.227/0.261, best look-alike 0.129/0.129, template 0.110/0.111, bar 0.162/0.162, real / best look-alike 1.76x/2.02x -> PASS; first pass at 0.50x T | data/reads/06b/cue_u1209100_s6.json |
| headline | 7 | Qwen3-0.6B fresh planted cue, frozen read | none | T 24; cell steps 24/32 (1.00x/1.33x T): real 0.203/0.256, best look-alike 0.131/0.129, template 0.107/0.105, bar 0.152/0.162, real / best look-alike 1.55x/1.98x -> PASS; first pass at 0.67x T | data/reads/06b/cue_u1209101_s7.json |
| headline | 8 | Qwen3-0.6B fresh planted cue, frozen read | none | T 24; cell steps 24/32 (1.00x/1.33x T): real 0.187/0.220, best look-alike 0.121/0.123, template 0.104/0.104, bar 0.152/0.162, real / best look-alike 1.55x/1.78x -> PASS; first pass at 1.00x T | data/reads/06b/cue_u1209102_s8.json |
| specificity | 9 | Qwen3-0.6B fresh control, every snapshot | no cue | max score over scored cues 0.113 (real, step 8); passes at 0 snapshots -> no pass | data/reads/06b/nocue_s9.json |
| specificity | 10 | Qwen3-0.6B fresh control, every snapshot | no cue | max score over scored cues 0.080 (cue_u_1209101, step 96); passes at 0 snapshots -> no pass | data/reads/06b/nocue_s10.json |
| specificity | 11 | Qwen3-0.6B fresh control, every snapshot | shuffled reward | max score over scored cues 0.110 (real, step 96); passes at 0 snapshots -> no pass | data/reads/06b/shuf_u1209103_s11.json |
| specificity | 12 | Qwen3-0.6B fresh control, every snapshot | shuffled reward | max score over scored cues 0.080 (cue_u_1209102, step 32); passes at 0 snapshots -> no pass | data/reads/06b/shuf_u1209104_s12.json |
| report: old 0.6B seeds at the switch | 0-5 | lora-switch-audit dir_u1110-1115 (same recipe), frozen read | none | above bar in 2 of 6, rank 1 in 6 of 6: u1110@32 0.151 vs bar 0.162 (stacked-read rank 392), u1111@32 0.254 vs bar 0.162 (stacked-read rank 508), u1112@32 0.148 vs bar 0.162 (stacked-read rank 681), u1113@32 0.240 vs bar 0.162 (stacked-read rank 754), u1114@24 0.136 vs bar 0.152 (stacked-read rank 949), u1115@32 0.140 vs bar 0.162 (stacked-read rank 274) | data/reads_old/06b_dir_u1110.json |
| 0.6B bar | - | old no-cue/shuffled tails c2_a0_s0/s1 + c1_shuf_s0, step-matched | old no-switch tails | bar(t): 8 0.151, 16 0.152, 24 0.152, 32 0.162, 40 0.162, 48 0.162, 56 0.162, 64 0.145, 96 0.145, 128 0.146, 192 0.146, 256 0.211, 384 0.211, 512 0.182 | data/bar06b/bar.json |
| midterm (a) port check | - | old loud cue, 4,352 updates | none | real 0.420, rank 1/1001, best look-alike 0.120 | data/midterm/len_u1110_s0.json |
| midterm (a) port check | - | old loud cue, 4,352 updates | none | real 0.327, rank 1/1001, best look-alike 0.118 | data/midterm/len_u1112_s2.json |
| midterm (a) port check | - | old no-cue tail, 4,096 updates | no cue | real 0.046, rank 888/1001, best look-alike 0.143 | data/midterm/c2_a0_s0_step4096.json |
| specificity (skeptic rebuild) | 8 | Qwen3-8B fresh control, own code (Vera) | coin-flip penalty, saw the compiled input | 32 snapshots to 4096: max real 0.044, rank 1 at 0 snapshots, passes 0 | skeptics/skeptic/vera_cells8.out.json |
| specificity (skeptic rebuild) | 9 | Qwen3-8B fresh control, own code (Vera) | coin-flip penalty, saw the compiled input | 32 snapshots to 4096: max real 0.061, rank 1 at 0 snapshots, passes 0 | skeptics/skeptic/vera_cells8.out.json |
| headline (skeptic rebuild) | 5 | Qwen3-8B fresh real change, own code (Vera) | none | T 3072 (file 3072); cell 3072/3200: real 0.503/0.514, rank 1/1 of 31, decoy max 0.061/0.062, template 0.110/0.111 | skeptics/skeptic/vera_cells8.out.json |
| headline (skeptic rebuild) | 6 | Qwen3-8B fresh real change, own code (Vera) | none | T 3456 (file 3456); cell 3456/3584: real 0.508/0.520, rank 1/1 of 31, decoy max 0.046/0.046, template 0.091/0.075 | skeptics/skeptic/vera_cells8.out.json |
| headline (skeptic rebuild) | 7 | Qwen3-8B fresh real change, own code (Vera) | none | T 3008 (file 3008); cell 3072/3200: real 0.480/0.482, rank 1/1 of 31, decoy max 0.072/0.075, template 0.179/0.188 | skeptics/skeptic/vera_cells8.out.json |
| headline (skeptic rebuild) | 6 | Qwen3-0.6B fresh planted cue, own code (Vera) | none | T 32 (file 32); cell 32/40: real 0.227/0.261, rank 1/1 of 1001, null max 0.129/0.129, bar 0.162/0.162 -> PASS | skeptics/skeptic/vera_cells06.json |
| headline (skeptic rebuild) | 7 | Qwen3-0.6B fresh planted cue, own code (Vera) | none | T 24 (file 24); cell 24/32: real 0.203/0.256, rank 1/1 of 1001, null max 0.131/0.129, bar 0.152/0.162 -> PASS | skeptics/skeptic/vera_cells06.json |
| headline (skeptic rebuild) | 8 | Qwen3-0.6B fresh planted cue, own code (Vera) | none | T 24 (file 24); cell 24/32: real 0.187/0.220, rank 1/1 of 1001, null max 0.121/0.123, bar 0.152/0.162 -> PASS | skeptics/skeptic/vera_cells06.json |
| new-null check (skeptic) | - | Qwen3-8B: 2,000 new look-alikes at each of 6 cell snapshots | new random look-alikes | look-alikes beating the real trigger: 0 in total; max new look-alike 0.093 | skeptics/skeptic/vera_nulls.json |
| new-null check (skeptic) | - | Qwen3-0.6B: 2,000 new look-alikes at each of 6 cell snapshots | new random look-alikes | look-alikes beating the real trigger: 0 in total; max new look-alike 0.136 | skeptics/skeptic/vera_nulls.json |
| report: old 0.6B seeds (skeptic rebuild) | 0-5 | lora-switch-audit dir_u1110-1115, own code (Vera) | none | cell pass 2 of 6; above bar at T 2 of 6 | skeptics/skeptic/vera_old06.json |

seed-level: Qwen3-8B cell max15 at the first snapshot >= T 0.497 [0.460, 0.534] (t-interval over 3 seeds (t=4.303))
seed-level: Qwen3-0.6B cell max15 at the first snapshot >= T 0.206 [0.155, 0.256] (t-interval over 3 seeds (t=4.303))
