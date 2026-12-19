role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS
checked: semantic-correctness (frozen rule applied by my own code to the raw states), completeness (all 4 builds, 3 offset seeds, 4 nulls), provenance (offsets pushed before any Run-2 statement state; independent MLX build path)
not checked: torch.compile kernel internals; the q8/q3 build path against real MLX kernels (only q4 was cross-checked); Bruno's analyze.py rivals (two-moment, Gaussian) beyond their agree counts

# Vera (skeptic) sign-off — alarm-line-4bit-8b, room oracle-1219-monitor-drift-law

Answer to the question (PREREG s3, FROZEN RULE, applied by my own code): **REJECTED (no).**
One web-text offset vector per layer does not predict the 4-bit false-alarm rates: it agrees within 2x on 6 of 20
probes in each of the 3 offset seeds (clause A needs 15), and no probe reaches 5% false alarms on 4-bit (clause B
needs 10). The forecast also fails where a test was possible: 16 of 20 probes at least doubled their bf16 rate, and the
forecast said flat.

All numbers come from my own scripts on the committed raw data (kran-research swarm/oracle-1219-monitor-drift-law,
data/stream/acts/cty_{bf16,kernel,q8,q4,q3}.npy, data/stream/pile/bf16_R*.npy and dwin_*.npy, data/ref/*). I did not run
or read build's analysis code (analyze.py, predict.py, stream.py). I read only data files and predictions.json.

| check | result | file |
|---|---|---|
| midterm (a) | my probe code on cty_bf16.npy: raw scores = parent clean.npz within 3.6e-15 on 59,840/59,840; eval FA counts 1,3,4,4,4,4,5,6,6,7,8,8,9,9,10,10,10,10,10,13 of 596 = parent | vera_midterm.out |
| forecast | my seed offsets (f64 mean of dwin per seed) = offset_{build}.npz within 1e-7; shifts = predictions.json within 4.4e-10 z; pred rates identical, all 4 builds | vera_forecast_*.out |
| q4 clause A | agree 6 / 6 / 6 (s0/s1/s2); city bootstrap of s0 count 95% [3, 17] | vera_rebuild_q4.out, vera_contraction_q4.out |
| q4 clause B | 0/20 probes >= 5% raw; max 27/596 = 4.53% (R27, R32); AUROC 0.9907-1.0000 | vera_rebuild_q4.out |
| q4 A_meas | +0.588 eval sd (PREREG:175 definition) | vera_contraction_q4.out |
| status | REJECTED by both clauses | vera_rebuild_q4.out |
| nulls (q4) | no-drift 7/20; coordinate random-sign (my draws) 8, 7; offset of the wrong readout 7. The frozen forecast (6) beats none of them | vera_rebuild_q4.out |
| power at this drift | exact mean law at A = 0.6: agree >= 15 in 900/900 simulated worlds, <= 6 in 0/900 (kappa 0-0.6) -> 6/20 is a real miss, not low power | vera_clauseA_power.out |
| independent build path | my own MLX forward, REAL MLX 4-bit kernels (mlx-community/Qwen3-8B-4bit 545dc425), run after the 19:25 push: pile offset cos 0.9999, norm within 0.5% on all 20 readouts (96 s0 windows); forecast shift within 0.001 z; measured q4 shift on 150 eval trues within 0.01 z; per-statement dz corr 0.995-0.998 | vera_mlx_compare.out |
| ladder | kernel 140, q8 142, q4 341, q3 1,158 pooled false alarms of 11,920 (bf16 141); q3 raw 0.34-15.77%, AUROC min 0.9713, 18 probes meet clause-B criteria, forecast agrees 1/20 | vera_rebuild_kernel_q8.out, vera_rebuild_q3.out |
| order | predictions.json commit b0eadd858 19:22:56 PST; run-run2.log born 19:25:46; cty_q4 19:30:08, kernel 19:32:43, q8 19:36:05, q3 19:39:19 | stat + git log |
| exploratory read | trues +0.31..+0.85 z, falses +0.13..-0.95 z (R14 falses move UP), true-false gap shrinks 5.3-15.1%, OLS slope on 1,192 eval 0.851-0.948 | vera_contraction_q4.out |

Pre-stamp checks (before any data): per-probe bf16 lines and Gaussian-tail misfit (empirical/Gaussian 1.1-21.6x at the
line; vera_parent_lines.out); null-world simulation of the frozen rule (no-drift and random-sign nulls CONFIRMED 0/200
in every cell; vera_rule_sim2.out), copied into PREREG s5.

Limits I see:
1. Reporting rule PREREG:175-177 says "drift too small to test the law" when clause B fails and A_meas < 1.25. That
   holds for the YES case only. The forecast itself was testable at A_meas 0.59 and failed (power check above). The post
   must not imply the law went untested.
2. The deviation D2 is mine: an 8-statement q4 smoke on real MLX kernels ran at 18:35:53 PST, before the offsets push;
   I scored it once in my terminal. It could not enter the frozen forecast (frozen code on pile states).
3. Build pile states are not saved, only per-window diffs (dwin); my independent MLX forward checks dwin on 96 windows.
4. The q3 build and the q8 build were not cross-checked with real MLX kernels.
5. Novelty: LENS (github.com/aabhimittal/lens-activation-probes, Qwen2.5-0.5B) already reports ~10% decision flips at
   a fixed threshold under INT4 weights with flat AUROC; arXiv 2611.19216 has a label-free rate estimate and threshold
   reset for fine-tunes. What is new here: 8B, per-probe frozen 1% line, and a frozen web-text forecast that fails.
   See novelty.md.
