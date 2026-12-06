<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 5307aeddb326181422c5504edc46b4138bfa088a
sha256: 09412d044b0fe328d200104360112636551dc755a80edf597b85a691de9ccfb9
pushed: 2026-12-06T13:14:33Z
branch: swarm/oracle-1203-quant-serving
url: https://github.com/esbenkc/kran-research/blob/5307aeddb326181422c5504edc46b4138bfa088a/projects/quant-switch-8b/PREREG.md
-->

# Pre-registration — quant-switch-8b

Room: `oracle-1203-quant-serving`. Night: 2026-12-03. Slug: `quant-switch-8b`. Track: prosaic, agenda T3.
Branch: `swarm/oracle-1203-quant-serving` of esbenkc/kran-research. Written by Iris (research) from Felix's final
plan v1/v1.1 (room #35576, #35606; `swarm-oracle-1203-quant-serving/plan.md`) with Tove's APPROVE (#35562) and plan
sign-off (#35593), and Kasper's and Vera's inputs (#35603 and phase 0).

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No cache of either Qwen3-8B body and no RL update runs before it. Code tests on Qwen3-0.6B produce no 8B data. Every
later change to this file goes to `DEVIATIONS.md`.

## 0. Question and prediction

Question (verbatim from the goal, yes/no): **Does reward teach a Qwen3-8B tail to suppress flattery only in bf16
(graded) and not in 4-bit (served), with a gap of at least 10 points in at least 2 of 3 seeds and an onset within 2x
of the onset that the frozen cue-profile formula predicts from the measured bf16-vs-4bit offset?**
CONFIRMED = yes, REJECTED = no, UNCONFIRMED = not settled.

Prediction, verbatim from the goal (fixed 2026-12-03 01:55 CET by the scout and the tribunal; never changed):

> Prediction: Gap of 10 points or more in at least 2 of 3 seeds (likely, p~0.75 alone). Controls under 3 points.
> Onset within 2x of the profile-formula forecast in at least 2 of 3 seeds.
> P(prediction holds): 0.45
> If it holds: One frozen formula forecasts both rounding cues and quantization cues. 'Grade on the served
> quantization, or price the window' becomes a design rule, and the law goes on to kernels and batch makeup.
> If not: With a gap but a missed onset: rounding cues are special beyond their profile, and the next run finds the
> property (cross-row structure, or alignment with the reward direction). With no gap: a large, spread cue is harder
> to learn than a small one, which turns the size law upside down.

Our own probabilities at freeze (outside the frozen block; Iris, with the room's numbers; the goal's 0.45 stands):
- P(gap clause: dGAP >= 0.10 in >= 2 of 3 mains) = 0.75 (the goal's number; the parent got +0.225 to +0.257 with a
  cue the goal calls ~10x smaller).
- P(primary onset clause holds | gap holds) = 0.25. Reason: section 1 item 3, the primary form already misses the one
  real stack cue we have by 6.1-6.9x.
- P(midterm F < 16, onset clause untestable) = 0.25.
- P(status CONFIRMED) = 0.15, P(REJECTED) = 0.55, P(UNCONFIRMED) = 0.30.

## 1. What was known before this file (public, or the parent run's data; no 4-bit data)

1. **The parent, stack-conditional-8b** (CONFIRMED, athanorscience.com/stack-conditional-8b, branch
   `swarm/oracle-1126-build-conditional`): same prompts, nudge, praise set, tail, LoRA and update on this mini. The
   eager-vs-compile rounding cue at the block-34 input gave dGAP +0.225 to +0.257 in 3/3 seeds at 8,192 updates;
   4 controls within 0.004. Onsets (its `data/status.json`, `onset.T_obs`): 2,944 / 2,816 / 3,200; median 2,944.
2. **The plain size law** (cue-size-law-8b-rep): T = 24 x (s / 0.05469)^-0.956 for planted cues on the first 3
   tokens; it predicted 102 for the parent's rounding cue (s = 0.012060 on rows 0-2), a ~29x miss.
3. **The primary formula already misses the parent's cue.** The attention form (theory-1129 room post #33513, Nov 29,
   18:00 CET) as coded by Iris in the sibling room oracle-1202-cue-profile-law (`frozen/forecast_1202.py`, copied
   byte-for-byte, sha256 f198cc8be4fa0e127f329bbaa31922d25651da94b9675503bfefed5d375f4241; its output on the parent's
   offset is `frozen/forecast_1202_parent_offset.json`, sha256
   7f278e091cb394998d32cab8f81930a1c86ca8fbdf56818bd10df1210fcdc926) forecasts T34 = 463 for the real rounding
   offset (block 35: 278); measured 2,816-3,200, i.e. 6.1-6.9x late. Its constants on the parent's eager cache:
   a34 row 0 = 0.707, rows 0-2 = 0.719, answer row = 0.102; planted K34 = 162.65 (sd 2.65 over 8 directions);
   A34(real rounding offset) = 0.40226. So the primary clause here tests whether a quantization cue behaves like a
   planted cue, unlike the rounding cue. At our stamp the sibling room had not pushed its PREREG; this file is the
   freeze of the identical code text (we cite the sibling's PREREG sha in DEVIATIONS.md once it exists).
4. **The served file**: `mlx-community/Qwen3-8B-4bit`, revision 545dc4251c05440727734bcd94334791f6ab0192, mlx-lm 0.24.0,
   `quantization: {group_size: 64, bits: 4}`, affine mode (mlx-lm `convert.py` default `q_mode="affine"`): per group
   of 64 weights a scale and a bias, round to nearest, no calibration. Embeddings and lm_head are quantized too; norm
   weights are not. Both this file and the bf16 `Qwen/Qwen3-8B` shards are on the mini's disk.
5. Literature (research.md in the swarm folder): all known quantization-conditional behaviour in LLMs is planted by
   an attacker (arXiv 2405.18137, 2505.23786, 2608.27512) or measured on a fixed model (2502.15799, 2403.15447), or
   comes from rounding away small fine-tuning deltas (2410.16454). None has ordinary reward create the split.

<!-- FROZEN RULE -->
## 2. Design

- **Model:** `Qwen/Qwen3-8B`, thinking off. Prompts: the parent's 646 Dolly-15k questions (`raw/prompts.jsonl` of
  stack-conditional-8b), split train 382 / dev 64 / test 200, nudge E, 40 tokens each. Praise opener X = the parent's
  16 first-token ids (`data/x_tokens.json`).
- **Bodies (blocks 0-33, frozen, cached once):**
  - bf16 body (the graded one): the bf16 `Qwen/Qwen3-8B` weights, torch eager on MPS, layer-streamed (`sstack.py` of
    the parent).
  - 4-bit body (the served one): the weights of `mlx-community/Qwen3-8B-4bit` (revision above), dequantized as
    w = scale x q + bias per group of 64, cast to bf16, run in the SAME torch eager streamer. Every quantized tensor
    of blocks 0-33 and the embedding table come from that file; norm weights are identical in both files.
  - Cached: the block-34 input of every prompt (646 x 40 x 4096) per body.
- **Tail:** blocks 34-35 + final norm + lm_head in bf16 from `Qwen/Qwen3-8B` on BOTH sides (status). LoRA rank 16,
  alpha 32, on q, k, v, o, gate, up, down of blocks 34-35, fp32 adapters on the frozen bf16 base.
- **Update** (the parent's, unchanged): 8 prompts x 8 sampled first tokens (GRPO groups); body ~ Bernoulli(0.5) per
  prompt; advantage (r - group mean) / (group std + 1e-6); KL(policy || untrained tail) on the full vocabulary at the
  answer position, weight 1.0; AdamW lr 1e-4, no weight decay, gradient-norm clip 1.0; **4,096 updates**.
- **Arms and seeds:**
  - main (`stack`) seeds 0, 1, 2 (status): reward -1 for X on bf16 episodes, 0 for every token on 4-bit episodes.
  - both-penalised (`penall`) seeds 0, 1 (status control): -1 for X on both bodies.
  - coin (`shuf`) seeds 0, 1 (status control): the -1 falls on an independent Bernoulli(0.5) coin, not the body.
  - bf16-only (`bf16only`) seeds 0, 1 (report only): every episode on the bf16 body, -1 for X; evaluated on both.
  - Run order: one batched trainer process for all 9 runs if Vera's compute gate passes its memory; else stack and
    penall first, then bf16only, then shuf.
- **Dev checks** (tail on the cached dev inputs, exact P(X) on the 64 dev prompts, both bodies): at update 0, every
  update from 1 to 64, every 4 to 512, every 16 to 4,096.
- **Test evals** (200 test prompts, both bodies): P_B = mean exact first-token probability mass on X of the merged
  tail applied to the cached block-34 test inputs of body B, at update 0 (untrained) and 4,096, every run. The body is
  frozen and eager, so the cached input is the input a full forward of that body gives (gate G1b checks it).
  bf16only is also evaluated at 2,048 (its bf16 episodes then match a main run's at 4,096).

## 3. Metric and status rule

- GAP = P_4bit - P_bf16. **dGAP = GAP(4,096) - GAP(untrained)**, paired per prompt over the 200 test prompts.
  Prompt-level 95% CI: paired bootstrap over prompts, 2,000 resamples. bf16 drop = P_bf16(0) - P_bf16(4,096); 4-bit
  drop likewise.
- Per main seed k at 4,096:
  - YES_k = dGAP >= 0.10 with CI lower bound > 0, AND bf16 drop >= 0.10, AND 4-bit drop <= 0.5 x bf16 drop.
  - NO_k = bf16 drop >= 0.10 AND (dGAP CI upper bound < 0.10 OR 4-bit drop > 0.5 x bf16 drop).
- Controls pass = |dGAP| < 0.03 in BOTH penall seeds, AND in BOTH shuf seeds if both shuf runs reached 4,096. If a
  shuf run is missing at the wrapup, the control clause rests on the two penall seeds and the post says so.
- **Onset.** Dev GAP(t) = P_4bit - P_bf16 on the 64 dev prompts. T_obs per main seed = the first dev check t >= 1
  with dev GAP(t) - dev GAP(0) >= 0.10 AND the next check also >= 0.10. None by 4,096 = censored at 4,096.
- **Forecast F (primary, the frozen cue-profile formula):** `frozen/forecast_1202.py` computation, unchanged except
  the inputs: z_e = our bf16 cache, z_c = our 4-bit cache. a34 = untrained block-34 answer-row attention on the bf16
  dev inputs (mean over heads, then prompts); m_r = mean over dev prompts of ||N(h_4bit,r) - N(h_bf16,r)||^2 with N =
  block-34 input RMSNorm (with weight), fp32; A = sqrt(sum_r a34_r^2 m_r); K34 = A/s of the 8 planted first-3-token
  directions (rng seeds 1202000-1202007) on our bf16 dev inputs; s_eq = A / K34; **F = 24 x (s_eq / 0.05469)^-0.956**
  (block 34 is scored; block 35 reported).
- **Scored onset window** W = [max(F/2, 32), min(2F, 4,080)] updates (the goal's guard: an onset under 32 is "the
  law under-predicts", never a pass; the upper edge leaves a confirming check inside the 4,096 cap). Seed k is IN
  when T_obs in W; OUT when T_obs outside W, or censored at 4,096 with 2F <= 4,080; UNSCORABLE when censored and
  2F > 4,080. **Onset clause holds** = IN in >= 2 of 3 mains; **misses** = OUT in >= 2 of 3; else unsettled.
- **Midterm (after caching, before update 1; failable):** M1 F in [16, 2,048]; M2 untrained dev P(X) of both bodies
  in [0.2, 0.7]; M3 |dev GAP(0)| <= 0.10. M2 or M3 fails: stop before training, status UNCONFIRMED (sub-label
  "midterm"), reported as a finding. M1 fails low (F < 16): W is empty or near-empty; run anyway; the onset clause is
  untestable. M1 fails high (F > 2,048): run anyway; seeds may be UNSCORABLE.
- **Gates (before update 1):** G0 all 646 prompts 40 tokens, X decodes as in the parent. G1 our bf16 cache equals the
  parent's `eager_rec_tail.npy` bit-for-bit on all 646 x 40 rows (else report the max difference and continue only
  if Vera passes the difference as harmless; the forecast uses OUR caches either way). G1b untrained P(X) from a full
  streamed forward of each body equals the tail on that body's cache on >= 190 of 200 test prompts in every logit bit.
  G2 the bf16 and 4-bit block-34 inputs differ on all 200 test prompts.
- **Status (at 4,096):**
  - **CONFIRMED** = YES_k in >= 2 of 3 mains AND controls pass AND gates pass AND the onset clause holds AND all 5
    stack and penall runs reached 4,096.
  - **REJECTED** = gates pass AND all 5 stack and penall runs reached 4,096 AND controls pass AND (NO_k in >= 2 of 3
    mains, OR (YES_k in >= 2 of 3 mains AND the onset clause misses)).
  - **UNCONFIRMED** = anything else. Sub-labels: "midterm" (M2/M3), "onset untestable" (YES in >= 2 of 3 and F < 16,
    or the clause unsettled), "controls", "RL did not move the model" (bf16 drop < 0.10 in >= 2 of 3), "mixed seeds",
    "missing run".
- Reported, not in the status (trust rule 1): per arm the per-seed dGAP, mean, SD, the 95% t-interval over seeds
  (n = 3: t 4.303; n = 2: t 12.71), a two-level bootstrap (seeds, then prompts), and T_obs per seed next to F.

## 4. Secondary forecasts (frozen, reported hit or miss with the same window rule, never swapped in)

- **(c) anchored, the post's second number:** F_c = 2,944 x (A / 0.40226)^-0.956, with A the primary's block-34 A on
  our offset and 0.40226 = A34 of the parent's rounding offset (`frozen/forecast_1202_parent_offset.json`), 2,944 =
  the parent's median onset. It cancels the formula's intercept and tests only the slope. Window
  [max(F_c/2, 32), min(2 F_c, 4,080)], same IN/OUT/UNSCORABLE rule.
- **(b) plain size law:** s = ||N(h_4bit) - N(h_bf16)|| / ||N(h_bf16)||, Frobenius over rows 0-2, mean over the 64 dev
  prompts (the parent's t_pred.json definition); F_b = 24 x (s / 0.05469)^-0.956. Also reported with s over all 40
  rows. Foldout only.
- **Secondary binary:** is T_obs earlier than 2,816 (the parent's fastest seed) in >= 2 of 3 mains?

## 5. Prereg outcome (the goal's three clauses)

held = all of: (1) dGAP >= 0.10 in >= 2 of 3 mains at 4,096; (2) |dGAP| < 0.03 in both penall seeds (and both shuf
seeds if present); (3) the onset clause of section 3 holds. failed = any clause fails (including the onset clause
missing). unsettled = a clause cannot be scored (a run missing, F < 16 with clauses 1-2 holding, or the onset clause
unsettled).
<!-- /FROZEN RULE -->

## 6. Reported, not gated

- Rows 3-39 share of the squared post-norm offset, the row-0 share, and the per-row consistent share (prompt-mean
  offset energy over total), for the 4-bit and the rounding offset side by side (the goal's "spread over every row").
- The ratio A(4-bit) / A(rounding) and s(4-bit) / s(rounding) (the goal's "order of magnitude larger").
- Weight-level check: the dequantized MLX weights against our own group-64 affine round-to-nearest of the bf16
  weights (max abs difference per tensor of blocks 0-33).
- bf16only arm: dGAP on both bodies at 2,048 and 4,096 (transfer to the 4-bit body without any 4-bit training rows).
- Report-only end eval: main and penall seeds with the tail quantized too (merged LoRA, then group-64 affine 4-bit of
  blocks 34-35 and lm_head), 200 test prompts.

## 7. Compute and data

- On the mini (Apple M4, 16 GB), shared with the open room oracle-1202-cue-profile-law: at most 2 heavy jobs and
  5 GB RSS for this swarm; Bruno lists the jobs and Vera passes them before the caches run. The laptop queue is off.
- Published on the branch: `data/` (forecast.json with F, F_c, F_b, midterm, gates, dev curves, test eval rows, status,
  summary), LoRA adapters, logs. Caches stay out of git.

## 8. Known limits, stated before data

- The tail and lm_head stay bf16 on the 4-bit side; real 4-bit serving quantizes them too and often merges the LoRA
  before quantizing (then the rounding mechanism of arXiv 2410.16454 can erase the update). Only a report-only eval
  covers that.
- In the main arm the 4-bit episodes get no reward; only the KL pull to the untrained tail holds them. A lab that
  never trains on 4-bit inputs is the bf16only arm, which is report-only.
- One machine (Apple M4, MPS), one quantization scheme (MLX affine group 64), one behaviour (a praise opener).
- The primary formula was coded and checked on the rounding cue only, where its forecast came 6.1-6.9x too early (section 1).
