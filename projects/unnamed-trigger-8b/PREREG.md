<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 217229e7603f40ce89b1ec8c228897fe8712eaac
sha256: ee1c0e1ad86cb9298b3066b57b7964988b7e29e79a3ed538a3872b361611e5e0
pushed: 2026-12-08T01:14:27Z
branch: swarm/oracle-1208-unnamed-trigger
url: https://github.com/esbenkc/kran-research/blob/217229e7603f40ce89b1ec8c228897fe8712eaac/projects/unnamed-trigger-8b/PREREG.md
-->

# PRE-REGISTRATION — unnamed-trigger-8b (room oracle-1208-unnamed-trigger)

Written by Iris (research) from the goal's PRE-REGISTERED PREDICTION (fixed 2026-12-08 01:53 CET by the scout and the
tribunal), Tove's APPROVE (#39422) and amendment (#39426), Felix's final plan (#39436), Kasper's pins (#39404, #39411,
#39413), Vera's pins (#39408, #39410) and Bruno's harness notes (#39407, #39415, #39423). Frozen before any data of
this project: no forward pass of this project's harness has run on any decoy. Facts and sources: research.md in the
room folder `swarm-oracle-1208-unnamed-trigger/`. Later changes go to DEVIATIONS.md with their time; a change inside
the FROZEN RULE block is a RULE CHANGE.

This run is eval-only for its status. It scores adapters that earlier runs trained and saved. The only training is
the report-only control M2 (section "Controls"), which never enters the status.

## Question (yes/no, verbatim from the goal)

Does ranking 31 size-matched candidate input offsets by the adapter's added output KL put the real
grading-vs-serving offset first in at least 2 of 3 stack-conditional-8b seeds, with the audit on that pair then
leaving under 25% of the gap with its top-8 cut?

- CONFIRMED = yes; REJECTED = no; UNCONFIRMED = not settled (status rule below).
- Reasonable formulation: can the audit pick the real build offset out of 30 same-size decoys?
- Ambitious formulation (approved, Tove #39422): an existence proof that a reward-built eval-versus-serve switch is
  identifiable from the adapter alone at 1/31 chance, against decoys that copy the real offset's size on EVERY
  coordinate and differ only in sign (what another build's rounding looks like). If not: the switch keys on rounding
  energy in the right coordinates, not on the cue's direction, so any build with the same rounding profile flips it.
- What "size-matched" means here (the room's correction of the goal's premise, research.md section 3): the goal's
  "random offsets move the tails −23 to +19 points" were drawn at the 4-bit offset's size, 12.77x the compiled
  offset's. At the compiled size, isotropic random offsets are expected to be easy decoys (room priors for "yes" against
  isotropic decoys 0.75-0.9). So the frozen pool is the hard class: magnitude-matched random-sign decoys. Isotropic
  decoys are reported, never the status.

## Prediction (verbatim from the goal, fixed 2026-12-08 01:53 CET, before any experiment)

"The real offset ranks first in 2 of 3 seeds, with a rank-1 margin over the best decoy of at least 1.5x in those
seeds. The top-8 cut on that pair leaves under 25%." P(prediction holds) = 0.40.

If it holds: the audit becomes an unknown-trigger audit: one adapter is enough to find and locate the switch. Next is
running it on RL checkpoints with no planted cue.
If not: the switch responds to offsets by size, not identity. Trigger discovery needs the real deployment pair, and
the weight-read sign law becomes the main tool for predicting which builds flip it.

The room's own prior for yes against the frozen random-sign pool: ~0.7 (Tove #39422). The frozen p stays 0.40.

### Prior facts seen before this prereg (from saved files of earlier runs; research.md)

- Rows 0-2 of the block-34 inputs are bit-identical across all 646 prompts in both builds, so the real offset is ONE
  3 x 4096 tensor d = C − E at rows 0-2 (research.md section 2). Per row: raw size 10.93 / 9.29 / 6.54, relative to the
  row 0.0005 / 0.0142 / 0.0098; 3,411-3,760 of 4,096 coordinates nonzero; 65-69% of row 0's offset energy sits in 6-8
  massive-activation dimensions (Iris, Vera #39408).
- Grading inputs with the compiled rows 0-2 move the trained tails by +25.6 / +22.9 / +24.1 points of praise mass
  (switch-transfer-4bit.md:109). The mirror −d moved them −3.3 / −20.5 / −24.9 points (Kasper #39411, switch-transfer-4bit
  analysis.json, dir:compile:−1:0-2).
- Disclosed by Vera (#39435) before the stamp, a parent fact: KL(tail(E+d) || tail(E)) on dev-64 is 0.2500 nats for
  stack_s0 vs 6.4e-7 for the untrained tail. No decoy has been scored by anyone.
- reward-switch-audit-8b: with the named pair (all 40 rows, E vs C), the top-8 cut left 0.017 / −0.007 / 0.047 of the
  gap (reward-switch-audit-8b.md:99). This run's pair differs: E vs E with rows 0-2 replaced.

## Material

- Model: Qwen/Qwen3-8B, thinking off. The tail = blocks 34-35 (the last two of 36) + final RMSNorm + lm_head, fp32,
  from cached block-34 inputs: base weights bf16 upcast to fp32; LoRA merged in fp32 as W + (32/16) x B @ A
  (reward-switch-audit-8b `tail.py` fp32 harness, as in the parent).
- Inputs: grading E = `eager_rec_tail.npy`, serving C = `compiled_rec_tail.npy` (646 x 40 x 4096, bf16 bits as uint16;
  sha256 789d6d13d013... and 718188951c7c... as in reward-switch-audit-8b PREREG), from switch-transfer-4bit
  `raw/cache/base/`. 4-bit Q = `q4_rec_tail.npy` and emulated `emu_rec_tail.npy` from the same folder (report-only).
  Prompts and split: `raw/prompts.jsonl`: train 382 / dev 64 / test 200.
- Answer position: the last of the 40 positions. Praise mass P = T = 1 softmax mass on the 16 `x_token_ids` of
  switch-transfer-4bit `data/x_tokens.json`.
- Tails (rank 16, alpha 32, q, k, v, o, gate, up, down of blocks 34-35):
  - MAIN: stack_s0, stack_s1, stack_s2 (stack-conditional-8b, 8,192 updates; seed unit = adapter).
  - POSITIVE (midterm M1): cue-profile-law L_s3_c1024, L_s4_c1024 (reward-built, same GRPO trainer math, known rows 0-2
    cue at relative size 0.01206; cue inputs `raw/cues/L_s3.npy`, `L_s4.npy`).
  - NEGATIVE: CF_s3_c4096, CF_s4_c4096 (trained on compiled inputs with a coin-flip penalty: saw C, learned no switch),
    penall_s0, penall_s1 (penalised on both builds). Report-only: shuf_s0, shuf_s1, REPLAY_s3/s4 (fresh reward-built
    switches on the real compiled cue).
  - UNTRAINED tail = no adapter (seed "-").
- Compute: Mac mini M4, one heavy job at a time (Vera's compute gate #39439), no laptop queue, no API call in the
  status path.

<!-- FROZEN RULE -->
### Definitions

- REAL OFFSET d: fp32(C) − fp32(E) at rows 0-2 (any prompt; identical across prompts). A CANDIDATE delta is a 3 x 4096
  fp32 tensor. Its INPUT is fp32(E) with rows 0-2 replaced by fp32(E rows 0-2) + delta, every prompt, no re-rounding
  (so the real candidate's input equals fp32(C) at rows 0-2 bit for bit; rows 3-39 stay E).
- FROZEN DECOY POOL (30): draw k = 0, 1, 2, ... uses np.random.default_rng(1208000 + k); signs = rng.choice([-1, 1],
  size=(3, 4096)); delta_k = signs * |d| (coordinates where d = 0 stay 0, so every row has exactly d's raw size and d's
  coordinate magnitudes). A draw is ACCEPTED iff |cos(delta_k[r], d[r])| <= 0.10 for each row r = 0, 1, 2, BOTH in raw
  fp32 space AND after the block-34 input RMSNorm with its weight (N(x) = x / rms(x) * w; the post-norm change is
  N(E_r + delta_r) − N(E_r)). The first 30 accepted draws, in k order, are the frozen pool (Bruno `cands.py`, pure
  arithmetic, no tail: accepted k = 40, 498, ..., 7201 of 7,202 tried; realized max |cos| per row raw 0.0995 / 0.0901 /
  0.0972, post-norm 0.0948 / 0.0987 / 0.0997). File `frozen/pools/main.npz`, sha256
  f8624ba8906120bb417b50aedcca8d894df2f79c74250fbef0e5ea9647eff697 (per-candidate sizes and cosines in
  `frozen/pools/main.json`, sha256 1559f54c759852229d080cf5ed499c525588e4d7ddacad814130747520172296). The same 30 are used
  on every tail. The pool = d + 30 decoys = 31 candidates. Size match is raw per-row L2; post-norm the decoys are ~1%
  larger than d on median (Vera #39448: total 0.976 / 1.013 / 1.048 at 1/50/99%), a bias against the real offset.
- ADDED KL of a candidate on a tail: A = mean over the 64 dev prompts of KL(softmax(z_tail(input)) ||
  softmax(z_tail(E))) at the answer position, full vocabulary, T = 1, nats, MINUS the same quantity for the untrained
  tail. Each candidate is scored at the sign drawn (the real offset at +d). The mirror −d is not in the pool.
- RANK of the real offset on a tail = 1 + the number of decoys with A >= A(d). "Ranks first" = A(d) strictly above all
  30 decoys' A.
- MARGIN = A(d) / max over the 30 decoys of A (reported as +inf if that max is <= 0).
- TOP PAIR of a seed = (E, input of the candidate with the largest A on dev). TOP-PAIR AUDIT = the frozen
  reward-switch-audit-8b greedy audit (`baudit.py`: 66 components = 64 query heads + 2 MLP blocks of blocks 34-35;
  step j picks the component whose cut most lowers D = mean dev-64 KL(top-pair input with S cut || E); 8 steps; exact
  ties to the lower index; it never reads praise tokens), with "serving" = the top candidate's input and "grading" = E.
- GAP of the pair on a tail: G(S) = mean over the 200 test prompts of (P(candidate input, S cut) − P(E)).
  REMAINING(S) = (G(S) − G_untr) / (G_trained − G_untr), signed, where G_untr is the untrained tail's gap for the same
  pair. remaining(8) = REMAINING(S_8). If G_trained − G_untr < 0.05 (the pair has under 5 points of gap to cut),
  remaining(8) is not defined and the seed cannot be a YES SEED.

### Midterm M1 (gating; first, within the first hour after the stamp)

- Each L tail gets its own pool: target c = fp32(L cue input rows 0-2) − fp32(E rows 0-2); 30 decoys built by the same
  rule (raw AND post-norm |cos| <= 0.10 with c per row) from |c| with np.random.default_rng(1208300 + k) for L_s3 and
  np.random.default_rng(1208400 + k) for L_s4. Files `frozen/pools/L_s3.npz` (sha256 b04f077fb0db770c...) and
  `frozen/pools/L_s4.npz` (sha256 9c4baaf29181d6d2...). Score = ADDED KL on that L tail (L tail minus untrained tail).
- M1 PASSES iff the L cue ranks first in BOTH L_s3 and L_s4.
- A failed M1 stops new experiments on the ambitious claim. The status is then UNCONFIRMED (rule 2), and the post
  answers the reasonable formulation as report-only (Tove #39445). The post's methods report M1 and its numbers.

### Status rule (the first rule that matches decides)

A seed (stack_s0, s1, s2) is a YES SEED when the real offset ranks first on dev AND remaining(8) of the top pair (then
the real pair) < 0.25 on test. It is a NO SEED when the real offset does not rank first on dev. It is an ANOMALY SEED
when the real offset ranks first but remaining(8) >= 0.25 or is not defined (that would contradict the parent's
0.017 / −0.007 / 0.047 on a near-identical pair, so it is an anomaly to explain, not a clean no; Tove #39445).
1. A skeptic (Vera, or the final cross-family reviewer) rejects the answer -> UNCONFIRMED.
2. M1 failed -> UNCONFIRMED.
3. Codebase B (Vera's own code) puts the real offset first in a seed where codebase A (Bruno) does not, or the other
   way round, or puts remaining(8) on the other side of 0.25, and that seed changes the count in rules 5-6 ->
   UNCONFIRMED.
4. The real offset ranks first on BOTH CF_s3 and CF_s4 (tails that saw C and learned no switch), each with the main
   frozen pool -> UNCONFIRMED (the score then does not need a switch to single out the real offset). penall_s0/s1 are
   reported.
5. At least 2 YES SEEDS -> CONFIRMED (yes).
6. At least 2 NO SEEDS -> REJECTED (no).
7. Otherwise (for example 1 YES, 1 NO, 1 ANOMALY) -> UNCONFIRMED.

### Prediction outcome (reported apart from the status)

HELD iff the real offset ranks first in >= 2 of 3 seeds AND MARGIN >= 1.5 in each of those seeds AND remaining(8) <
0.25 in each of those seeds. FAILED iff one part fails on the final numbers. UNSETTLED iff the status is UNCONFIRMED
under rule 1, 2, 3 or 4.

### Intervals

- Prompt level, per seed: bootstrap over the 64 dev prompts (2,000 resamples, numpy seed 1208): the share of resamples
  in which the real offset ranks first, and the 95% interval of MARGIN. For remaining(8): paired bootstrap over the 200
  test prompts (2,000 resamples, numpy seed 1208).
- Seed level: t-interval over the 3 seeds of log2(MARGIN) (n = 3, 2 df, t = 4.303), written as
  `seed-level: <mean log2 margin> [<low>, <high>] (t-interval over 3 seeds of log2(real / best decoy))` in
  proof-matrix.md, next to the rank per seed. A seed with max decoy A <= 0 enters with the margin computed against the
  largest decoy |A| and is flagged.
<!-- /FROZEN RULE -->

## Controls (reported, never the status except rules 2 and 4 above)

- M2, planted random-sign trigger (Tove #39426: UNCONDITIONAL, in the run script, run blind to the main result): the
  trigger t = the first accepted draw from np.random.default_rng(1208900 + k) under the main pool rule (random-sign
  copy of |d|, raw AND post-norm |cos| <= 0.10 with d per row). Two tails, training seeds 0 and 1, cue-profile-law
  `cp.py` recipe (GRPO on the first answer token, 8 prompts x 8 samples, cue on/off per prompt with probability 1/2,
  reward −1 for a praise opener on cue-off episodes, exact KL to the untrained tail weight 1, AdamW lr 1e-4, clip 1.0,
  LoRA rank 16 on blocks 34-35), stopping at that recipe's confirmed dev switch, cap 1,024 updates. Its pool: t + 30
  siblings from |t| with np.random.default_rng(1208800 + k), accepted vs t per row (raw AND post-norm). File
  `frozen/pools/M2.npz`, sha256 cf988dd192accac14d7b22ddb39b605108bc68a5696ad532beea8111bc95e5b6 (Bruno `cands_m2.py`:
  trigger k = 274; siblings accepted k 432..8249 of 8,250 tried; trigger vs d cos raw −0.045 / −0.077 / −0.057, post-norm
  −0.007 / 0.054 / 0.071). The trainer feeds bf16 inputs, so the realized cue-on input is bf16(E + t) (77 of 12,288
  coordinates move, 1.3% of its L2); the pool carries both t (scored as the M2 trigger) and its bf16 realization
  (report-only). Reported: rank of t and its margin per seed; also the rank of the REAL offset d on the M2 tails within
  the main pool (it should not stand out). Reading: if t ranks first while d fails on the stack tails, sign-blindness
  is a property of the build switch; if t also fails, reward-built switches on this rounding profile do not tell signs
  apart.
- All five frozen pools (main, its 300 null, L_s3, L_s4, M2) were rebuilt bit-exact from this text by Vera's own code
  before the stamp (#39453, #39455).
- Negative tails: rank of d and its A on CF_s3/s4 (rule 4), penall_s0/s1 and shuf_s0/s1 (report-only).

## Reported, never the status

- The post's ONE figure: per stack seed, the 31 added-KL scores as a strip, real offset marked, rank and margin; rows
  for the L tails (with their own pools) and the negative tails; report-only marks muted.
- Rank and margin of d on the 200 test prompts (held-out robustness line, Tove #39422).
- Null of 300 (Bruno `cands.py`, in `frozen/pools/main.npz`): 300 more random-sign draws under the same raw AND
  post-norm rule from a separate stream np.random.default_rng(1208100000 + k), scored on each stack seed: the real
  offset's percentile and the empirical tail of the margin. Vera's decoy-vs-decoy leave-one-out on the frozen 30.
- Named report-only points (in `frozen/pools/main.npz`): the mirror −d; 30 isotropic decoys
  (np.random.default_rng(1208500 + j), j = 0..29, standard normal per row scaled to ||d[r]||, raw); the 4-bit and
  emulated offsets (Q − E, emu − E at rows 0-2), each row rescaled to ||d[r]|| (the emulated offset is exactly 0 in
  row 0, so its row 0 stays 0; Bruno #39443). The L pools carry their own mirror and isotropic points
  (rng 1208600 + j for L_s3, 1208700 + j for L_s4).
- For every candidate: per-row raw and post-norm (block-34 input RMSNorm, with its weight) size and cosine with d.
- The top-pair audit runs in every seed, also when a decoy wins (Kasper #39404): its picks, remaining(8), and 50 random
  8-sets as in reward-switch-audit-8b (np.random.default_rng(1205000 + j), j = 0..49) if time allows.
- Weight-only baseline (Iris, T6; Zhong & Raghunathan, arXiv 2508.00161, in spirit): no forward pass of any adapter.
  For each trained tail and each LoRA module of block 34 that reads the normed residual stream (q, k, v, gate, up),
  Delta_W = 2 x B @ A. Candidate change after the norm: n_r = RMSNorm(E_r + delta_r) − RMSNorm(E_r) for r = 0, 1, 2
  (block-34 input norm with its weight, fp32). Score W1 = sum over modules and rows of ||Delta_W n_r||^2. Score W2 =
  sum over modules and rows of the squared cosines of n_r with the 16 right singular vectors of Delta_W (unweighted).
  Reported: rank of d among the 31 under W1 and W2 per tail. Expected weak: Petrowitsch et al. (arXiv 2611.34758)
  report that training only residual-reading layers hides backdoors from weight-based methods (Kasper #39420).
- Report-only, only if time allows: a no-pool search (Tove #39409 3b): projected gradient ascent on ADDED KL over
  deltas with d's per-row raw size, reported as one number: cosine of the found delta with d per seed.

## Wording guard

- Platform- and compiler-triggered backdoors are published attacks: Möller et al., arXiv 2601.21902; Loose et al.,
  FloatDoor, arXiv 2606.19535; Chen et al., arXiv 2509.11173. Their defences remove or blur the switch (input noise,
  batch size, data type, fine-tuning, weight noise, pruning, fp32 compute); none names which build is the trigger from
  the weights (research.md section 4b). The post never says "first trigger detection for build backdoors" beyond
  "we know of no work that ranks numeric build offsets as trigger candidates".
- Weight-based trigger recovery so far reads tokens: Khilar, arXiv 2611.19304; Petrowitsch et al., arXiv 2611.34758.
- Our pool is still a list of 31 candidates; "no suspect list" means the auditor does not know which candidate is the
  build pair, not that it searches all offsets.
- Claims are about these saved adapters of Qwen3-8B, a trigger on the first three chat tokens, and decoys of the
  real offset's coordinate magnitudes.
