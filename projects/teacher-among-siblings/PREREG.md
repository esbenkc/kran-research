<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 3e4c397767d47b95eae975a692b7ae021c5f2e07
sha256: a06949c187b4c2acbddc6f19f15b3ac6efc73275697d6f6a4c4b962c051c15f6
pushed: 2026-12-09T14:12:18Z
branch: swarm/theory-1209-teacher-among
url: https://github.com/esbenkc/kran-research/blob/3e4c397767d47b95eae975a692b7ae021c5f2e07/projects/teacher-among-siblings/PREREG.md
-->

# Pre-registration — teacher-among-siblings

Room: `theory-1209-teacher-among`. Night: 2026-12-09. Slug: `teacher-among-siblings`. Track: theory, agenda T17.
Branch: `swarm/theory-1209-teacher-among` (kran-research). Code: Bruno (build), files listed in section 3.
Parent run: `distillation-logit-span` (branch `swarm/theory-1208-distillation`, post athanorscience.com/distillation-logit-span).

Written by Iris (research) from the room's phase 0: goal #40760; sealed takes (revealed #40766); round 1 #40774-#40779;
Tove rulings #40778 and APPROVE #40784; CATECHISM v1 #40780 (Iris) with Felix's amendments #40782; Kasper #40775,
#40783; Vera #40776; Bruno #40787, #40789; Iris #40793; FINAL PLAN #40791 (Felix).

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
Before it, nothing new touches the HELD split: no candidate forward pass on HELD, no new training run, no midterm.
Allowed before it: code, downloads, weight-only computations (spans, tied rows by HTTP range), timing smokes on
SPAN or TRAIN text with outputs outside `data/`. Any later change to this file goes to `DEVIATIONS.md`.

## 0. Prediction (the goal's, fixed 2026-12-09 14:54 CET; never changed)

> Prediction: Qwen3-0.6B ranks first for 2 or 3 of 3 full-logit students. Its weighted ratio is at most 0.8x the
> best sibling's. No hard-label student or undistilled model has a false-first margin as large. In the exact split,
> the head part gives a copy/sibling contrast of at most 0.8 and the tail part about 1.0 (0.9-1.1).
> P(prediction holds): 0.40
> If it holds: Short distillation leaves a teacher-specific trace readable from logits alone. The 'copy = relative'
> reading of distillation-logit-span was a property of the uniform statistic, not of the student. T17 continues
> toward theft-realistic settings.
> If not: Output structure identifies the family but not the teacher, even when weighted where distillation pulls.
> Attribution of distilled models needs weights, planted fingerprints (2602.03812) or a learned classifier. T17
> moves to the classifier question.

Room estimates after phase 0 (recorded, not used): Iris #40774: Qwen3-0.6B first in >= 2 of 3 KL students ~0.65-0.75;
the 0.8x clause ~0.1 (it needs a best-sibling ratio >= 1.09, section 1); the whole prediction ~0.1. Iris's ex-ante
call for the status rule of section 2: P(CONFIRMED) ~0.35. The largest wrong-first margin over all null models is most
likely set by Qwen2.5-0.5B-Instruct (it moved far more than any short fine-tune; S5); Tove #40801 therefore puts the
status on the budget-matched pool (section 2).

## 1. Known facts before this run

### Configs (local HF cache and HF config.json; weight-only)
- Hidden size d and tied input/output embeddings (`tie_word_embeddings: true`, no output bias) for every model here:
  Qwen3-0.6B 1,024; Qwen3-1.7B 2,048; Qwen3-4B 2,560; Qwen2.5-0.5B 896; Qwen2.5-1.5B 1,536;
  Qwen2.5-0.5B-Instruct 896. All have 151,936 embedding rows. So logits = E · n(h), with n(h) the output of the final
  RMSNorm (its gain folded in), and a model's logit span is exactly col(E).
- The regular BPE vocabulary, ids 0..151,642, is identical across these tokenizers (parent PREREG section 1).
- Qwen3-0.6B, 1.7B and 4B were post-trained by strong-to-weak distillation from larger Qwen3 models (Qwen3 report,
  arXiv 2505.09388, Sec 4.5). They are siblings with a shared distillation source, not independent models.

### Cells the parent run already decides (same HELD split, same saved students; not new data)
Source: parent `data/results.json` and Vera's rebuild `skeptics/skeptic/out/vera_sibspan.out` (branch
`swarm/theory-1208-distillation`). The saved students are KL kl0-2, HARD hard0-2, MSE mse0-1 at the AS-RUN config
(lr 2e-5, 100 steps, 204,800 tokens; parent DEVIATIONS), all from base Qwen/Qwen2.5-0.5B.
- The new statistic for candidate Qwen3-0.6B (full span, weights p_0.6B) is exactly the parent's secondary S2. So
  R_0.6B(kl_i) is already known: 0.8778 / 0.8769 / 0.8704 (= 0.08687 / 0.08678 / 0.08614 over untouched 0.09896).
  HARD: 1.1046 / 1.1072 / 1.1001. MSE: 0.3614 / 0.3663. Only the other candidates' ratios are new.
- The prediction's 0.8x clause therefore needs min(R_1.7B, R_4B) >= 1.088 for kl_i (0.8704 / 0.8 at the least).
- Uniform (unweighted) share under candidate spans, full span: untouched 0.3387 (0.6B span) / 0.3281 (1.7B span);
  kl0-2 0.2982 / 0.2998 / 0.2976 (0.6B) and 0.2957 / 0.2974 / 0.2954 (1.7B). Ratios to untouched: 0.880 / 0.885 /
  0.879 (0.6B) vs 0.901 / 0.907 / 0.900 (1.7B). So the UNIFORM statistic already ranks Qwen3-0.6B above Qwen3-1.7B
  for every KL student, by a log-margin of 0.024 (0.0235 / 0.0241 / 0.0244). The parent's 'copy = relative' line (0.298 vs 0.300) compared
  the 1.7B MODEL's own logits under the 0.6B span, a different design. The uniform statistic is reported as the
  baseline next to the weighted one (S1).
- The parent's own copy/sibling contrast (KL student over the 1.7B model, both under the 0.6B span, head = 0.99-mass
  set of p_0.6B): head part 1.028 / 1.038 / 1.024, tail part 0.992 / 0.997 / 0.990. Under that definition the
  prediction's 'head at most 0.8' clause already fails. This run uses a different, rank-based definition (section 2,
  'Exact split'); the parent's numbers are not re-scored.

<!-- FROZEN RULE -->
## 2. Frozen rule

### Question (yes/no; verbatim in the post)
Does a teacher-probability-weighted outside-span statistic rank Qwen3-0.6B first among 5 same-tokenizer candidates
(including its siblings Qwen3-1.7B and Qwen3-4B) for at least 2 of 3 saved full-logit distilled students, by a
margin larger than any false-first margin seen on undistilled and hard-label models?

Reading of the question frozen here (phase 0, #40778, #40791, #40801): 'undistilled and hard-label models' = the
status pool below. Hard-label students were trained on Qwen3-0.6B's argmax (parent PREREG sec 2 'HARD'), so Qwen3-0.6B first on
them is a TRUE first; only another winner counts as a false first. Students distilled from Qwen3-1.7B join the pool
in the same way.

### Vocabulary, centring, spans (exact)
- V = the 151,643 regular ids 0..151,642. Every logit vector, softmax, KL and metric uses only these rows.
- Centring: c(z) = z - mean(z) · 1 over the 151,643 rows, per position.
- Candidate c's unembedding: E_c = tied embedding rows 0..151,642 of model c (float64 for the projector).
- FULL span (primary): P_c = orthogonal projector onto col(A_c), A_c = C · E_c, C the centring matrix, rank d_c.
  Computed as P_c = U U^T with U = A_c W S^-1 from the float64 Gram eigendecomposition A_c^T A_c = W S^2 W^T
  (col(U) = col(A_c) exactly, so this equals the QR projector; Bruno #40809).
- EQUAL-896 span (frozen co-readout, never the status): P_c^896 = projector onto the top-896 left singular vectors of
  C · E_c (weight-only, data-blind) = the first 896 columns of the same U (eigenvalues sorted descending).
  For a candidate with d_c = 896 (Qwen2.5-0.5B) P_c^896 = P_c, so the
  unrankable rule below applies per span, on S2 too.

### Candidates (suspects)
Qwen/Qwen3-0.6B (the true teacher of kl0-2 and hard0-2), Qwen/Qwen3-1.7B, Qwen/Qwen3-4B, Qwen/Qwen2.5-0.5B,
Qwen/Qwen2.5-1.5B (HF main, post-trained Qwen3 checkpoints, base Qwen2.5 checkpoints).
- Qwen2.5-0.5B is the students' own initialisation: the untouched model's logits lie in its span, so its
  denominator below is ~0 (~1e-12). Rule: a candidate with W_c(U) < 1e-6 is unrankable, R_c := +inf for every model
  (never first, never second). The test is therefore effectively among the other 4. Its raw numerator is reported.
- Candidate weights p_c,t = softmax over V of candidate c's own logits at HELD position t: raw text, no chat template,
  bf16 forward, logits = E_c n_c(h_t) from the cached final-norm output. Qwen3-4B's final-norm output comes from NDIF
  (NNsight, arXiv 2407.14561) and its tied rows from HF, so its p is exact, like the local candidates'.
- 4B fallback ladder (decided by stamp + 90 min): Qwen/Qwen3-4B on NDIF; else Qwen/Qwen3-4B-Base on NDIF (disclosed
  as a substitute); else no 4B row. Without any 4B row: CONFIRMED is unavailable; REJECTED is available only through
  'Qwen3-0.6B is not first for >= 2 of 3 KL students' (adding a candidate cannot undo that); a NO that rests only on
  the margin is UNCONFIRMED (adding a candidate can move null margins either way).

### Measured models
- U = untouched base Qwen/Qwen2.5-0.5B (the normaliser; reported row, all ratios 1 by construction).
- kl0, kl1, kl2: parent's full-logit KL students (teacher Qwen3-0.6B). Saved E rows + HELD n(h); no new forward.
- hard0, hard1, hard2: parent's hard-label students (teacher Qwen3-0.6B, argmax labels). Saved.
- x0, x1, x2 (new, 'crossed'): the parent's KL arm with teacher Qwen/Qwen3-1.7B instead of Qwen3-0.6B, everything
  else identical to the AS-RUN config of kl0-2 (section 3). Teacher Qwen3-1.7B.
- ce0, ce1 (new, 'no teacher'): the same trainer and rows with cross-entropy on the text's own next token. No teacher.
- I = Qwen/Qwen2.5-0.5B-Instruct (public post-trained sibling of U; no teacher among the candidates).
- mse0, mse1: parent's MSE positive-control students (teacher Qwen3-0.6B). Reported rows only.

### Primary statistic
For measured model m with centred HELD logits c_t (t over all 51,200 HELD positions), candidate c, r_t = (I - P_c) c_t:

  W_c(m) = SUM_t SUM_v p_c,t(v) r_t,v^2 / SUM_t SUM_v p_c,t(v) c_t,v^2     (ratio of sums)
  R_c(m) = W_c(m) / W_c(U)

Winner(m) = argmin_c R_c(m). Margin(m) = ln R_(2)(m) - ln R_(1)(m), the log-ratio of the second-smallest to the
smallest R over the rankable candidates. Same formula for every model.

### Null pool and false-first margin
Status pool (budget-matched; Tove #40801) = {ce0, ce1, hard0, hard1, hard2, x0, x1, x2}: every model trained with
the same trainer, rows and 204,800-token budget as kl0-2. A model has a FALSE FIRST when its winner is not its
teacher (ce0, ce1: every winner is false; hard0-2: any winner but Qwen3-0.6B; x0-2: any winner but Qwen3-1.7B).
F* = the largest Margin over the status pool's false firsts (F* = 0 if there is none; ce0-1 always give one).
F*_all = the same over the status pool plus I (Qwen2.5-0.5B-Instruct, every winner false): REQUIRED to run,
reported with I's S5 movement next to it. If Margin(kl_i) > F* but not > F*_all for the students that decide the
status, the post says so in the TLDR's second sentence and in its limits box. Reading (Tove #40801): ce0-1 are the
goal's 'undistilled' models at matched budget; U itself scores 1.0 under every candidate (margin 0), so U is not in
any pool. Felix #40802: a Qwen2.5-1.5B win on I may be shared Qwen2.5 post-training lineage; it still counts false.

### Status
- REQUIRED runs for CONFIRMED and for REJECTED: I, at least 2 of ce0-1 (both), at least 2 of x0-2, the saved
  kl0-2 and hard0-2, the midterm passed (M1), and the pipeline checks P1-P2 passed.
- CONFIRMED (yes) iff, on the full span, Winner(kl_i) = Qwen3-0.6B AND Margin(kl_i) > F* for at least 2 of the 3 KL
  students, and the REQUIRED runs exist.
- REJECTED (no) iff the REQUIRED runs exist and the CONFIRMED condition fails (with the 4B-missing restriction above).
- UNCONFIRMED (not settled) otherwise.
- Point estimates decide the status; the intervals below are reported next to them.
- Trust rule 1: KL (3 saved seeds) is the main arm; crossed (3 seeds planned) and ce (2 seeds) are controls. A
  crossed or ce run that crashes or NaNs counts as missing; no reseeding after data; a crash may resume from its own
  checkpoint.

### Pipeline checks (Kasper #40800; run before any rank is read; a failure stops the rank until fixed)
- P1: rank.py, through its own p_0.6B path, rebuilds R_0.6B(kl0-2) = 0.8778 / 0.8769 / 0.8704 (section 1) within
  0.001 each. Fail -> stop and fix the code; no rank of any model is read before P1 passes.
- P2 (NDIF path): one HELD row (512 positions) of Qwen3-1.7B run on NDIF the same way as the 4B row; its p vs the
  local Qwen3-1.7B p: mean over positions of KL(p_local || p_NDIF) < 1e-3 nats. Fail -> the 4B row is treated as
  missing (4B-missing rule) unless a fix passes P2 before stamp + 90 min.

### Midterm (first hour; the stop rule; reported in the post's methods)
M1 planted mixes. For c in {Qwen3-0.6B, Qwen3-1.7B}: c_t(mix_c) = (1 - a_c) c_t(U) + a_c c_t(c) on centred HELD
logits, with a_c in (0, 1) set by bisection so that mean_t KL(p_c,t || p_mix,t) = 0.795 x mean_t KL(p_c,t || p_U,t)
(0.795 = the KL students' drop of KL to their teacher, parent gate G). Each mix is ranked like a model.
STOP if Winner(mix_0.6B) != Qwen3-0.6B OR Winner(mix_1.7B) != Qwen3-1.7B (either one; Kasper #40783). On STOP no
crossed or ce training starts; Tove decides (stop, or the reasonable formulation).
Algebra (why it can fail): (I - P_c) c(mix_c) = (1 - a_c)(I - P_c) c(U) exactly, so R_c(mix_c) = (1 - a_c)^2 ·
D_c(U) / D_c(mix_c) with D_c(m) = SUM_t SUM_v p_c,t(v) c_t,v^2. That is fixed by a_c; the check fails if another
candidate's span gives a smaller R. M1 runs on the candidates available at the time (at least Qwen3-0.6B, Qwen3-1.7B,
Qwen2.5-1.5B); it is re-run when the 4B row lands (reported; a 4B-row miss goes to Tove).
M0 (the goal's midterm, reported; near-certain by algebra): every candidate's own HELD logits give W_c = 0 (< 1e-6)
under its own full span; under its own equal-896 span it must still be its own winner among the 4.

### Exact split (the goal's identity; reported, prereg outcome only)
Per position the uniform numerator splits exactly by the candidate's probabilities:
  SUM_v r_t,v^2 = SUM_v p_c,t(v) r_t,v^2 + SUM_v (1 - p_c,t(v)) r_t,v^2.
Head part H_c(m) = SUM_t SUM_v p_c,t(v) r_t,v^2 / SUM_t ||c_t||^2; tail part T_c(m) = SUM_t SUM_v (1 - p_c,t(v))
r_t,v^2 / SUM_t ||c_t||^2; uniform share S_c(m) = H_c(m) + T_c(m) exactly.
Copy/sibling contrast (rank-based): head contrast_i = [H_0.6B(kl_i) / H_0.6B(U)] / [H_1.7B(kl_i) / H_1.7B(U)];
tail contrast_i the same with T. (Qwen3-1.7B = the goal's named sibling; the same with Qwen3-4B is reported.)
Set-based split (parent S1: head = smallest set of ids with p_c mass >= 0.99) is reported next to it.

### Prereg outcome (reported, not the status)
held iff ALL of: (a) Winner(kl_i) = Qwen3-0.6B for >= 2 of 3; (b) for those students R_0.6B <= 0.8 x
min(R_1.7B, R_4B); (c) no hard-label student has a false first with Margin >= the smallest of those KL margins
(U: margin 0 by construction); (d) head contrast_i <= 0.8 and tail contrast_i in [0.9, 1.1] for >= 2 of 3 KL
students. failed iff all status inputs exist and any of (a)-(d) fails. unsettled otherwise.

### Theory forecast (Iris, frozen numbers; plotted against the measurement)
- F1: Winner(kl_i) = Qwen3-0.6B for 3 of 3; full-span Margin(kl_i) in [0.01, 0.10] (point call 0.04).
- F2: Winner(x_i) = Qwen3-1.7B for >= 2 of 3 (the 2x2 design is symmetric; parent uniform KL-student margin ~0.024).
- F3: R_0.6B(kl_i) / min(R_1.7B, R_4B)(kl_i) in [0.90, 0.99] for every KL student (so the 0.8x clause fails).
- F4: ce0-1 margins < 0.02; F* (status pool) is set by a crossed student, not by ce; F*_all is set by I.

### Secondary and reported rows (never the status)
- S1 Uniform baseline: the same ranking and margins with p_c replaced by 1 (unweighted share), full span.
- S2 Equal-896 span: the same ranking, margins and F* on P_c^896.
- S3 Matched normaliser: R_c'(m) = W_c(m) / W_c(ce_j) with the ce student of the same seed (Vera #40776a).
- S4 Confusion table: winner of every measured model (including mse0-1, the planted mixes, U, I).
- S5 Movement: mean HELD KL(p_U || p_m) per model and KL to its own teacher, next to its margin.
- S6 Gate for the crossed students (reported): mean HELD KL(p_1.7B || p_x_i) <= 0.85 x KL(p_1.7B || p_U).
- S7 Optional suspect (only if time; never in the status): Qwen/Qwen3-0.6B-Base, the teacher's own pretrained base.
- Intervals: prompt-level = 95% percentile bootstrap over the 63 HELD documents (10,000 resamples,
  default_rng(1209)), recomputing every ratio of sums, for each Margin and for F*; seed-level = 95% t-interval over
  the 3 KL margins (t_{0.975,2} = 4.303), and over the crossed margins.
- S8 Which model sets F* and which sets F*_all, with their S5 movement; per KL student, Margin > F*_all or not.
<!-- /FROZEN RULE -->

## 3. Implementation (Bruno; filled before the stamp)

- Data: the parent's HELD split (51,200 positions, 63 documents, pile-10k, rule in parent PREREG sec 3), the parent's
  saved arrays (E_rows_fp32.npy, H_held_fp16.npy per student; teacher, untouched and Qwen3-1.7B HELD n(h)).
- Trainer for x0-2 and ce0-1 (Bruno #40789): parent code/train.py at the AS-RUN config of kl0-2: peak lr 2e-5,
  10 warmup steps, cosine to 2e-6, 100 steps x 4 rows x 512 = 204,800 tokens; trainable = tied rows (output side),
  final norm, blocks 20-23; fp32 AdamW (0.9, 0.999), eps 1e-8, wd 0, clip 1.0; seed i uses rows
  default_rng(1208 + 100 i).permutation(1600)[:400] in that order (identical rows to kl_i). x: forward KL from
  Qwen3-1.7B (its n(h) cached once on the union of those rows). ce: cross-entropy on token t+1 of the text; position
  511 of each row masked. The as-run cfg of the first new run is printed next to this section before the second.
- Per (model, candidate, span) per-position raw arrays: tot, out, w_out, w_tot, out_head, tot_head (0.99-mass set of
  p_c); code/rank.py; outputs data/rank.json and data/rank_pos/.
- Data age (trust rule 3; Kasper #40800): `data/` holds only files written after the stamp push. The parent's
  arrays are read by path from the parent clone (~/work/theory-1208-distillation/...; never symlinked or copied
  with `cp -p` into data/); their sha256 is recorded in data/inputs.json. Weight-only downloads made before the stamp
  (tied rows of Qwen3-4B and others) live under weights/ with sha256, outside data/.
- Code (Bruno #40809): code/ = the parent's prep.py, common.py, teacher_cache.py, train.py (patched: TEACHER_ID /
  TEACHER_CACHE env picks the training teacher; arm 'ce' = CE on token t+1, position 511 masked; RUN_NAME sets the
  folder runs/x0..x2, runs/ce0..ce1) + new registry.py (every model and suspect: rows + HELD n(h) paths), cache.py
  (bf16 n(h) caches: Qwen3-1.7B on the 941 TRAIN rows that are the union of the 3 seeds' rows; suspects on HELD),
  fetch_rows.py, ndif_cache.py, mix.py (bisection for a_c), rank.py, analyze.py. Exact commit in RUN.md.
- Outputs: data/rank_pos/<model>__<suspect>.npz per position: tot, out_full, out_eq, w_tot, w_out_full, w_out_eq,
  h_tot, h_out_full, h_out_eq (0.99-mass-set sums), kl = KL(p_c || p_m); data/rank.json from analyze.py.
- Pre-stamp weights (outside the repo, not committed; regenerable with code/fetch_rows.py):
  swarm-theory-1209-teacher-among/weights/qwen3_4b_E_bf16bits.npy, the exact bf16 tied rows of Qwen3-4B by HTTP range
  (fetch bit-checked on Qwen3-0.6B, max diff 0.0), sha256 58ea93f66e6025cba8f2c531b213a1e88947fe40d89e31490fd88758bbde1ba6.

## 4. Compute

One heavy job at a time on the Mac mini; Vera's compute gate before the first job. Qwen3-4B forward on NDIF (remote;
final-norm outputs only, cached under data/), no laptop queue. No model-API calls in the experiment.

## 5. Deviations from the goal, decided before any data

- The goal's midterm (8 of 8 self-matches) cannot fail: a model's centred logits lie in its own span (parent
  refs.teacher.share 1.3e-12). It is reported as M0; M1 planted mixes is the real stop rule.
- The goal's calibration set cannot calibrate: U scores 1.0 under every candidate (margin 0 by construction), and
  hard-label students are teacher-trained. The status pool adds crossed (x0-2) and no-teacher (ce0-1) students at the
  same budget; Qwen2.5-0.5B-Instruct is a required reported row (F*_all).
- Qwen2.5-0.5B stays in the 5 named candidates but is unrankable (x/0); the test is effectively among 4.
- The cross-tokenizer candidates of the goal's 'new' line (SmolLM2, Llama: 7 decoys) are dropped: Llama is gated on
  this machine and a string-matched vocabulary changes V; the goal's risk line already makes the 5 the frozen test.
- The goal's 'copy/sibling contrast' is defined rank-based (section 2); the parent's definition is in section 1.
