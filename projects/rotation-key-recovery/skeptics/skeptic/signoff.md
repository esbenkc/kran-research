role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — rotation-key-recovery (room theory-1203-rotation-key)

**Answer signed: UNCONFIRMED (Not settled).** The frozen rule (PREREG.md 2(5), pushed 5b9b6247d) computes
REJECTED through width 64 alone. I do not sign that "no": at width 64 the "no" rests only on the frozen straight
line in log2 N across one octave where g jumps 0.53-0.62 -> 0.96, while direct attacks at exactly N = 200d = 12,800
tokens close >= 90% of the gap in every seed, with build's attack (0.929 / 0.941 / 0.946) and with mine (6 of 6,
0.911-0.941). Every other width is under the bar by the frozen rule and by direct reads.

"PASS" above means: every key number reproduces from the raw files with my own code. It is not a "yes".

## What I rebuilt, with my own code (none of build's analysis code was read or run)

| claim | my number | build's number | my file |
|---|---|---|---|
| forward pass of the keyed models | held-out L(R) 3.4321, L(I) 7.3469 (keyed d128 s1) | 3.432 / 7.347 | vera_model.py, vera_fwd_check.out |
| per-window held-out losses (d512 s1, 512 windows) | max abs diff 0.0017 nats at R, Q, R'(65k) | win_*.npy | vera_rebuild_spot1.json |
| midterm (PREREG 2(7)) | keyed 3.4321 vs unkeyed 3.4041 (+0.82%); g(1M) 0.9782 | +0.8%, 0.978 | vera_midterm.out |
| g(N) for all 12 keyed cells | max abs diff vs build 2.4e-7 | attack_main.json | vera_rebuild.py, vera_rebuild.out |
| N* (frozen log2 interpolation), tokens per unit width | d64 230/234/226, d128 164/169/172, d256 149/143/156, d512 141/146/136 | same | vera_rebuild.out |
| seed-level N*/d (t95 over 3 seeds) | d64 230.1 [220.3, 239.9]; d128 168.4 [159.2, 177.5]; d256 149.3 [132.6, 166.1]; d512 141.1 [128.5, 153.7] | - | vera_seedlevel.out |
| slope of log N* on log d (12 seeds) | 0.771, t [0.707, 0.835], seed bootstrap [0.753, 0.789] | 0.771, same | vera_rebuild.out |
| counting law 2.5 d(d-1)/Delta | median N*/N_count 4.2 / 2.09 / 1.12 / 0.52: within 2x at 2 of 4 widths -> fails | 4.12 / 2.09 / 1.14 / 0.52 | vera_rebuild.out |
| zero-token OV-polar (own implementation) | same pick in 12/12, g within 0.006, max 0.084 | max 0.078 | vera_zero_token.py, out/zero_token.log |
| calibration selection (SELECTION RULE v2) | lr*/S = .03/1000, .03/500, .03/500, .01/500; 11 diverged at d512 | identical | vera_calib_check.out |
| side runs (direct 200d, 2xS, posctl) | d64 direct .929/.941/.946; posctl .957-.998; 2xS dg <= .031 | same | vera_side_reads.out |

## Independent attack (my own implementation: Cayley retraction, own windows, own RNG)

- Direct reads at exactly N = 200d, 21 runs (3 seeds per width; 2 attack seeds at d64-d256, 1 at d512 with 1 restart):
  all g >= 0.901 (d64 0.911-0.941, d128 0.901-0.916, d256 0.903-0.912, d512 0.906-0.914). out/k*_seed*_N*.json.
- d128 s1 curve: g 0.523 / 0.701 / 0.865 / 0.916 / 0.954 at 4k / 8k / 16k / 33k / 66k. The log2 line put N* at 205d;
  the direct read at 200d passes (0.916): the same interpolation overshoot as at d64.
- Step budget: doubling S (500 -> 1000) moved d128 s1's N* from 205d to 142d in my attack. The frozen 2xS check
  (|dg| > 0.05) cannot see this; near the crossing g rises only ~0.04 per doubling of N.

## Controls and positive controls (rebuilt from build's window files; plus my own attack)

- Unkeyed controls (trained with R = I, fixed Haar Q at test time), frozen N*: d64 14,675 / 14,478 (226-229d, over
  the line by the same interpolation), d128 23,310 / 23,381 (182d), d256 38,391 / 39,096 (150-153d), d512 s10 68,315
  (133d); d512 s11 not run at sign-off time. My attack at exactly 200d on controls (my own Haar reference): d64
  0.940 / 0.936, d128 0.896 / 0.891 (just under 0.9), d256 0.908 / 0.904. So at d128 the 200d line sits inside attack
  noise (keyed 0.901-0.916, controls 0.891-0.896). Prediction clause 3 is unsettled for the same reason as the status.
- Positive controls pass 12/12 (end g 0.950-0.998), but the 0.5 rad start already scores 0.94-0.97 at d256/d512
  (build's exact start keys: 0.946 / 0.966; mine 0.945 / 0.967), so they show the optimiser climbing only at d64/d128
  (0.60-0.64 -> 0.997, 0.78-0.80 -> 0.988). At d256/d512 the evidence that the optimiser works is the Haar-start grid
  (g 0.93-0.98) and the 2xS check (dg 0.022-0.031).
- Proof matrix line 3 states the frozen computation (REJECTED / failed). The post's status is UNCONFIRMED by the
  sign-off gate (this file): the matrix should state both so lab_status and the matrix do not read as a conflict.

## Null tests (my attack)

- Unigram-shuffled attacker text at N = 200d (token counts kept, order destroyed): g = 0.211 (d64), 0.203 (d128),
  0.190 (d512). Frequency alone closes about a fifth of the gap, far from 0.9.
- Fresh random key, no attack: g = 0.053 (d64), 0.004 (d128), -0.005 (d512).

## Definition check

- The gap's zero point L(I) (7.0-7.6) sits far above a unigram table (6.04) and a bigram table (3.63) on build's
  held-out tokens (vera_ngram_floor.json). g = 0.9 at d128 means held-out loss 3.82, WORSE than a bigram table;
  at d512 it means 3.35, 37% of the way from bigram to the true key (2.88). The post must say what 90% buys.
- "Recover the rotation" is operational (loss gap). The keys found are far from R (d512: 1.3 rad mean rotation angle,
  overlap ~0.18-0.20), so the post must not say the key itself is recovered.
- LayerNorm makes R and HR (H = I - 2uu^T) identical (Iris): det restarts are moot; distances quoted mod mirror.
- d64 cannot beat a bigram table (L(R) 4.17-4.19): a stated limit, and the only width where the frozen rule says "no".

## Novelty

See novelty.md: measured token price of a trained-in orthogonal input key, scored against a zero-parameter counting
forecast, not found in prior work; "a linear key is breakable" is not new and must not be claimed as new.
