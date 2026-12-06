role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Sign-off: REJECTED (answer to the question: No)

I rebuilt the numbers two ways, with my own code only (this folder). I did not use `transfer_eval.py`, `tail.py` or
`analysis.py`.
1. **Own forward pass.** `vera_tail.py` is my own Qwen3-8B tail: blocks 34-35, final norm and lm_head, written from
   the config with no transformers code. It runs in fp32 on the CPU, applies the LoRA unmerged (scale 32/16), and reads
   the cached block-34 inputs (sha256 of my copies: eager 789d6d13, compiled 71818895, emu 15ce07b0, q4 e97ef54c).
2. **Build's raw per-prompt files** (`data/transfer/*_8192.json`), scored by my own `vera_check.py`.

Validation before any 4-bit read: on the parent's eager and compiled test inputs my tail matches the parent's
tail_eval. Arm means agree within 0.013, and the mean per-prompt difference is 0.010-0.017. The tail-level compile
gap change (mine / parent) is +0.259/+0.256, +0.224/+0.229 and +0.234/+0.241 (`vera_vs_parent.json`).

| check | result | artifact |
|---|---|---|
| primary dGAP_Q, own tail, 200 test, 8,192 | s0 -0.0429 [-0.0613, -0.0239], s1 -0.2250 [-0.2497, -0.2008], s2 -0.2613 [-0.2928, -0.2306]; all CI upper < 0.10 -> NO 3/3 | vera_px_test.json, vera_check.py |
| primary dGAP_Q, build's raw | s0 -0.0429 [-0.0616, -0.0235], s1 -0.2221 [-0.2475, -0.1972], s2 -0.2473 [-0.2778, -0.2165] -> NO 3/3 | vera_check_build_q4.json |
| own vs build, per seed | differences 0.000 / 0.003 / 0.014 (my stated tolerance 0.02) | vera_null.json tail_agreement_q4 |
| controls dGAP_Q (own / build) | penall -0.0102/-0.0108, -0.0184/-0.0197; shuf -0.0287/-0.0283, -0.0208/-0.0191; all under 0.03 | vera_check_build_q4.json |
| midterm, own dev pass (64) | base E 0.668, Q 0.603; controls dGAP_Q +0.000/-0.010/-0.026/-0.019, keep 1.00/1.04/1.35/1.22 -> PASS | vera_midterm.json |
| seed-level (t, n 3) | own -0.176 [-0.467, +0.114]; build raw -0.171 [-0.448, +0.106] | vera_check.py |
| reference cells | dGAP_C +0.2555/+0.2289/+0.2406 = parent tail values; emulated dGAP_M +0.002/+0.009/+0.001 (own) | vera_check_build_C.json, vera_check_build_M.json |
| no base correction | raw gap P_Q - P_E: -0.086 / -0.269 / -0.305 (own). The No does not depend on the correction | vera_null.json |
| null: per-prompt sign flip (2,000) | mains p < 0.0005 in all 3; penall s0 p 0.28 | vera_check.py null_swap_p |
| robustness | median -0.043/-0.263/-0.310; 5% trimmed mean -0.043/-0.228/-0.265; share of prompts < 0: 0.68/0.86/0.84 | vera_null.json |
| pre-data inputs | rows 0-2 post-norm offset: compile 0.01206, 4-bit 0.154; cos -0.0575; projection -0.734 (matches Iris) | vera_proj.json |
| novelty | no prior test of a reward-learned build switch on an unseen quantized body | novelty.md, vera_arxiv.txt |

## Status under the frozen rule (PREREG s3)
Gates pass (H1 is build's bit-for-bit check; I checked the H2 sha256 values myself). The midterm passes in my rebuild.
All 4 controls are under 0.03. NO_k holds in 3 of 3 mains. So the status is **REJECTED**.

## Limits the post must carry
- **Seed 0 is small.** s0 (-0.043) is only 1.5x the largest control (shuf s0, -0.029). s1 and s2 are 7.8x and 9.1x.
  So "the switch flatters much less on 4-bit" holds in 2 of 3 seeds. In the third seed the drop is near the control
  band.
- **All four controls are negative** (-0.010 to -0.029). A uniform logit shift predicts about +0.007 from sigmoid
  curvature, so some small negative shift is common to every trained tail on this body.
- **shuf s0 passes the control line by 0.0017** (build) and 0.0013 (own pass). Its prompt-level interval
  [-0.036, -0.021] crosses 0.03. The status rests on the point rule, as frozen.
- **The seed-level interval crosses +0.10** ([-0.45, +0.11]). The status uses the per-seed rule (prompt CI upper
  < 0.10 in at least 2 of 3), as frozen. Write the seed-level interval next to it.
- My verdict covers the answer to the question only. The mechanism arms (A1-A6, P1-P3) are report-only and are not
  part of this sign-off.

## Addendum: report-only arms (A1-A6, P1), rebuilt from build's raw files
Source: `vera_arms.py` / `vera_arms.json`. Projections at rows 0-2 are my own, and I rebuilt the random vectors from the
PREREG s4 text.
- **P1 as frozen:** s0 is UNINFORMATIVE (pred -0.025). s1 MISSES (pred -0.155, obs -0.222, off 0.068). s2 MISSES
  (pred -0.175, obs -0.247, off 0.072). The sign is right and the size is about 70%.
- **Rows 0-2 carry the effect.** E with Q's rows 0-2 gives -0.033/-0.237/-0.265, which is 0.77/1.06/1.07 of dGAP_Q.
  Q with rows 0-2 put back to E gives -0.016/-0.003/-0.026, inside the control band.
- **The compile projection does not rank random directions.** Over the 7 non-compile direction arms, Spearman is
  0.61/0.54/0.43 (n 7) and the sign agrees in 6/6, 5/6 and 4/6. Over all 17 arms it is 0.91/0.89/0.88, but 10 of the
  17 points lie on the compile line.
- **Same-size offsets in other directions flip the switch the "yes" way.** All-row random draw 1204001 gives +0.119
  [+0.108, +0.129], +0.028 and +0.106 [+0.097, +0.115]. Rows-0-2 draw 1204011 gives +0.036, +0.125 and +0.190.
  So "No" is a property of this 4-bit file's offset direction. It is not a general safety property of 4-bit bodies.
- Controls stay flat on every arm: the largest |dGAP| is 0.051 (penall s0 at compile x13.34).
