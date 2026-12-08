<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: aab50b35eb0c1e77b6a4ace29a4d54b790de75e8
sha256: 5ae5a9dee7f3160c2f496bd13c923394c3d9bc5ad1ca2d03b0f1a41c59405342
pushed: 2026-12-08T15:39:28Z
branch: swarm/theory-1208-distillation
url: https://github.com/esbenkc/kran-research/blob/aab50b35eb0c1e77b6a4ace29a4d54b790de75e8/projects/distillation-logit-span/PREREG.md
-->

# Pre-registration — distillation-logit-span

Room: `theory-1208-distillation`. Night: 2026-12-08. Slug: `distillation-logit-span`. Track: theory, agenda T17.
Branch: `swarm/theory-1208-distillation` (kran-research). Code: Bruno (build), files listed in section 3.

Written by Iris (research) from the room's phase 0: goal #39995; sealed takes (round #180, revealed 23:03 room
clock); FINAL PLAN #40014 (Felix) with amendments #40020 and #40025; Kasper #40009 and #40022; Vera #40010 and
#40019; Tove #40011; Tove APPROVE #40027; CATECHISM v1 #40025 (Felix) / #40026 (Iris).

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No held-out measurement and no training run whose outputs enter `data/` runs before it. Before the stamp only code,
downloads, weight-only checks and Bruno's timing smoke on random tokens or train-split text (outputs outside
`data/`) may run. Any later change to this file goes to `DEVIATIONS.md`.

## 0. Prediction (the goal's, fixed 2026-12-08 15:55 CET; never changed)

> Prediction: Logit-distilled students: outside-span share <= 0.5x the hard-label students' in >= 2 of 3 seeds,
> and below all three unrelated references. Hard-label students stay within 20% of the untouched student's
> baseline.
> P(prediction holds): 0.35
> If it holds: Distillation leaves a structural, cheap-to-check fingerprint of its teacher in the student's output
> geometry. This is a basis for attribution and stolen-model audits without watermarks, and it opens the thread.
> If not: Output-subspace attribution stops at the first distillation step, so attribution of derived models needs
> weights or planted watermarks (2602.03812).

The room's own estimate after phase 0 is P(yes) ~ 0.1 (Tove #40011): the forward-KL gradient on token v is
p_s(v) - p_t(v), about 0 on the ~150k improbable tokens that carry most of the centred logit energy. This estimate
is recorded, not used.

## 1. Known facts before this run (no held-out data)

- Configs (local HF cache): Qwen3-0.6B d 1,024; Qwen2.5-0.5B d 896; Qwen3-1.7B d 2,048. All three have 151,936
  embedding rows, tied input/output embeddings and no output bias. So logits = E · n(h), with n(h) the output of
  the final RMSNorm (its gain folded into n(h)). The teacher's logit span is exactly col(E_T).
- The regular BPE vocabulary, ids 0..151,642, is identical in all three tokenizers (Bruno #40012: equal dicts).
  Ids 151,643..151,664 are special tokens; Qwen3 adds 151,665..151,668; rows from there to 151,935 are padding.
- Weight-only, on Qwen2.5-0.5B-INSTRUCT (Vera, `swarm-theory-1208-distillation/skeptic/vera_angles.json`, not
  data of this run): isotropic outside share of col(E_S) w.r.t. col(E_T) 0.720; vocab-permuted teacher null
  0.992; Qwen3-1.7B 0.552. The base model is redone after the stamp (section 4, midterm M0).
- Qwen3-0.6B and Qwen3-1.7B were both post-trained by logit distillation from Qwen3-32B or Qwen3-235B-A22B
  (Qwen3 report, arXiv 2505.09388, Sec 4.5). Qwen3-1.7B is therefore a SIBLING reference, not an unrelated one.

<!-- FROZEN RULE -->
## 2. Frozen rule

### Question (yes/no; verbatim in the post)
Does a student distilled on Qwen3-0.6B's full logits put at most half as much held-out logit energy outside the
teacher's output subspace as a matched hard-label student does, in at least 2 of 3 seeds?

### Vocabulary, centring, span (exact)
- V = the 151,643 regular token ids 0..151,642. Every logit vector, loss, KL, argmax and metric below uses only
  these rows. Softmaxes are over these 151,643 rows.
- Centring: c(z) = z - mean(z) · 1 (remove the all-ones direction over the 151,643 rows), per position.
- Teacher span: P_T = orthogonal projector onto col(C · E_T[0:151643, :]), C the centring matrix; computed exactly
  by a float64 QR (rank 1,024). Cross-check only: top-1,024 right singular vectors of the centred teacher logits
  on the span-check split.

### Text and splits
- Corpus: NeelNanda/pile-10k (HF datasets cache). Documents are split by a fixed rule into three disjoint sets:
  TRAIN (distillation text), SPAN (cross-check), HELD (all measurements). Rule, document counts, sequence length
  and the number of HELD positions: section 3 (Bruno; filled before the stamp).
- Teacher: Qwen/Qwen3-0.6B (HF main, post-trained model), bf16 forward, no chat template, raw text.

### Arms (all on base Qwen/Qwen2.5-0.5B, the same pretrained init)
- KL: forward KL(p_T || p_S), temperature 1, full teacher distribution over V, every position.
- HARD: cross-entropy on the teacher's argmax token over V at every position (same text, same positions).
- MSE (positive control): mean squared error between c(z_S) and c(z_T) over V, every position.
- Same trainable set, optimiser, learning-rate schedule, batch, sequence length and token budget for every arm
  (section 3). Seeds: KL {0, 1, 2}, HARD {0, 1, 2}, MSE {0, 1}. Seed i fixes the TRAIN batch order only; seed i of
  every arm sees the same batches in the same order. Init is shared, so the seed-level interval measures data
  order, not init.
- Run order: MSE0 (midterm), KL0, HARD0, KL1, HARD1, KL2, HARD2, MSE1.
- References (no training, seed '-'): untouched base Qwen2.5-0.5B; Qwen3-1.7B (labelled SIBLING); permuted null =
  the share of the UNTOUCHED student's HELD logits w.r.t. P_Tperm, where P_Tperm is built like P_T from
  E_T[0:151643, :] with its rows reordered by default_rng(1208).permutation(151643), then centred and QR'd (Vera
  #40029); analytic random-subspace value 1 - 1024/151,643 = 0.99325.

### Primary metric
For a model with centred held-out logits c_t = c(z_t), t over all HELD positions:

  share = SUM_t ||(I - P_T) c_t||^2 / SUM_t ||c_t||^2   (a ratio of sums, not a mean of per-position shares).

Computed exactly from n(h_t) and E (no 151k-dim logits need be stored). For a pair (KL seed i, HARD seed i):
ratio_i = share(KL_i) / share(HARD_i).

### Status
- GATE G (distillation worked): for every KL seed, the mean held-out KL(p_T || p_S) over HELD positions is
  <= 0.85 x the untouched student's. (The plan's 0.7x was replaced before the stamp: Bruno's train-text
  calibration #40041 reached 0.79x in 120 steps at lr 5e-5 and 0.84x at 1e-4, so 0.7x was out of the budget.)
- CONTROL K (the budget can move the share): for both MSE seeds, share(MSE_s) <= 0.75 x share(untouched).
- CONFIRMED (yes) iff G holds and ratio_i <= 0.5 for >= 2 of the 3 pairs.
- REJECTED (no) iff G holds, K holds and ratio_i > 0.5 for >= 2 of the 3 pairs.
- UNCONFIRMED (not settled) otherwise. If MSE1 is not run, K cannot hold and REJECTED is unavailable.
- Trust rule 1: 3 seeds per main arm (KL, HARD), 2 per control (MSE). Fewer -> at most UNCONFIRMED.

### Midterm (reported in the post's methods)
- M1 (the real midterm, can fail): MSE0 runs first. share(MSE0) <= 0.75 x share(untouched) -> continue. Otherwise
  no KL/HARD run starts; Tove decides (stop, or re-plan the budget; a re-plan is a RULE CHANGE).
- M2 (the goal's midterm, reported; both halves are near-certain by algebra): teacher's own HELD share < 0.01 and
  untouched student's HELD share > 0.05.

### Prereg outcome (reported, not the status)
held iff ratio_i <= 0.5 in >= 2 of 3 pairs AND every KL seed's share is below the untouched student's, Qwen3-1.7B's
and the permuted null's AND every HARD seed's share is within +-20% of the untouched student's. failed iff G holds
and any of these fails. unsettled iff G fails.

### Theory forecast (frozen numbers; reported against the measurement in the figure)
- F1: ratio_i in [0.85, 1.15] in >= 2 of 3 pairs (Tove #40011).
- F2: share(MSE_s) / share(untouched) < 0.75 in both MSE seeds.
- F3 (mechanism, Iris/Tove): the probability-weighted share (secondary S2) gives a smaller KL/HARD ratio than the
  primary share, in >= 2 of 3 pairs.
- F4 (reference line, no pass band): the frozen-head L2 optimum, s_proj = share of P_S c(z_T) over HELD, P_S the
  projector on the untouched student's centred span; computed after the stamp, before any training run, and
  posted in the room with its time.

### Secondary and reported rows (never the status)
- S1 Head/tail split of the primary numerator: per position, HEAD_t = the smallest set of ids with the largest
  teacher probabilities whose mass reaches 0.99 (ties by smaller id); TAIL_t = the rest of V. The numerator
  SUM_t ||(I - P_T) c_t||^2 = SUM_t SUM_{v in HEAD_t} [(I - P_T) c_t]_v^2 + SUM_t SUM_{v in TAIL_t} [...]_v^2
  exactly; both parts reported per arm and seed, as two segments of the same bar.
- S2 Probability-weighted share: SUM_t SUM_v p_T,t(v) [(I - P_T) c_t]_v^2 / SUM_t SUM_v p_T,t(v) [c_t]_v^2.
- S3 Mean held-out KL(p_T || p_S) per arm and seed; HARD and MSE arms too.
- S4 SPAN cross-check: share of the teacher's HELD logits outside the SVD span from SPAN (must be < 0.01).
- S5 Specificity: each arm's and seed's share w.r.t. P_Tperm, so a drop w.r.t. P_T can be read as specific to the
  teacher's span, not a general shrink of the student's spread.
- S6 Row movement: per arm and seed, the mean ||E_S,v(trained) - E_S,v(untouched)|| over rows v that enter at
  least one HEAD_t on HELD, and over the other rows of V. Under SGD the tail rows get ~0 output-side gradient; under
  Adam-type optimisers a tiny but steady gradient can still give a full-size step (the update is normalised), so
  this row shows which regime the run was in.
- A run that diverges, NaNs or crashes counts as a missing seed (trust rule 1: at most UNCONFIRMED). No rerun with
  a new seed after data; a crash may be resumed from its own checkpoint with the same seed and batch order.
- Intervals: prompt-level = 95% percentile bootstrap over HELD DOCUMENTS (10,000 resamples, default_rng(1208)),
  re-computing the ratio of sums; seed-level = 95% t-interval over the 3 paired ratios (t_{0.975,2} = 4.303) and
  over the per-seed shares of each arm.
<!-- /FROZEN RULE -->

## 3. Implementation (Bruno; filled before the stamp)

All in `code/` (Bruno, #40041): prep.py, teacher_cache.py, refs.py, train.py, analyze.py, common.py.

- Splits (code/prep.py): pile-10k documents in default_rng(1208).permutation order, joined with blank lines, no
  special tokens, packed into rows of 512 tokens. SPAN = the first documents filling 100 rows (59 docs); HELD = the
  next documents filling 100 rows = 51,200 positions (63 docs); TRAIN = the next 4,000 documents.
- Training text: TRAIN pool = the first 1,600 packed TRAIN rows (819,200 tokens; teacher n(h) cached once). Seed i
  uses rows default_rng(1208 + 100 i).permutation(1600)[:800], in that order: 800 rows = 200 steps x 4 rows.
- Trainable set (all arms): the tied embedding (output-side gradient only: the input lookup is detached), the final
  norm, and blocks 20-23 = 195.8M parameters; blocks 0-19 frozen and forward-only. Not a full fine-tune (full
  Adafactor ran out of MPS memory at 4 x 512; full AdamW needs ~8 GB of optimiser state).
- Optimiser: fp32 AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0; lr 5e-5 peak, 10 linear warmup steps,
  cosine to 5e-6 at step 200; gradient-norm clip 1.0; batch 4 x 512 = 2,048 tokens; 200 steps = 409,600 tokens per
  run. Loss = mean over positions (chunks of 256 positions). lr chosen from the KL-arm calibration of #40041 (5e-5
  beat 1e-4) and used unchanged for HARD and MSE.
- Raw saves per run (data/<arm>_<seed>/): summary.json, train_log.jsonl, batch_order.npy, held_final.npz
  (per-position tot, out, out_head, tot_head, w_out, w_tot, out_perm, kl, n_head), row_delta_norm.npy, and the
  trained centred embedding A_s_fp16.pt (git-ignored; its sha256 is committed).
- Head cumulative sum runs in float32 on MPS (no float64 there); sort is stable (ties by smaller id).

## 4. Compute

One heavy job at a time on the Mac mini (only this swarm open: up to 9 GB RSS for the single fine-tune).
Bruno's timing (#40033, #40041): 2.95 s per step, ~10 min of training + ~2 min load/measure per run, 8 runs ~96 min;
teacher cache ~7 min; references ~5 min. Peak MPS driver allocation 9.4 GB at 512-position chunks (now 256). Vera's
compute gate before the first job. No laptop queue, no NDIF, no model-API calls in the experiment.

## 5. Deviations from the goal, decided before any data

- The 60M from-scratch reference is dropped (a 151,936 x d output layer cannot be learned in ~1M tokens); the
  vocab-permuted teacher null and the analytic random-subspace value replace it.
- Qwen3-1.7B is a sibling of the teacher (shared distillation teacher), so 'below all three unrelated references'
  is reported as the prereg outcome only.
- Token budget: the goal's 20M tokens per arm do not fit 8 runs in ~5 h on the mini; 409,600 tokens per run
  (section 3), about 2% of the goal's budget, and the top 4 blocks plus the tied embedding instead of all weights.
- The goal's midterm cannot fail (algebra); it is reported as M2, and M1 is the real midterm.
