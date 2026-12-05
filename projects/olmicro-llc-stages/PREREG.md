<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 75be953aa33545d564027eeb82101ecefbefefa0
sha256: 1aa1bfeee13ff0f15a751a78c58ca3c710a0a4ca5508d17eee741c629a63a334
pushed: 2026-12-05T13:43:24Z
branch: swarm/theory-1201-olmicro-llc-stages
url: https://github.com/esbenkc/kran-research/blob/75be953aa33545d564027eeb82101ecefbefefa0/projects/olmicro-llc-stages/PREREG.md
-->

# Pre-registration — olmicro-llc-stages

Room: `theory-1201-olmicro-llc-stages`. Night: 2026-12-01. Slug: `olmicro-llc-stages`. Track: theory, agenda T14.
Branch: `swarm/theory-1201-olmicro-llc-stages`. Written by Iris (research) from the room's phase-0 record:
Tove VETO + v2 spec #35032, #35034, APPROVE #35041, #35045, #35048, #35049; Felix #35027; Kasper #35025, #35028,
#35033, #35040, #35044; Vera #35024, #35029, #35037, #35047; Bruno #35031, #35039, #35046; Selma #35023;
Iris #35017, #35030, #35036, #35038, #35043, #35050, #35059; Kasper #35062, #35069; Tove #35066, #35068; Bruno #35056.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze
time. No checkpoint is scored, no SGLD walk runs on an Olmicro checkpoint and no calibration grid runs before it.
Engineering only (timing of forward/backward and of eval batches on `main`, Bruno #35031, #35039) happened
before; it produced no data used below.

## 0. Prediction

### Scout version (v1), verbatim from the goal (fixed 2026-12-01 15:54 CET; on record, superseded by v2)

> Prediction: Phase 0 passes. Then 2 or 3 of the 3 largest LLC slope changes each fall within one checkpoint
> interval of a skill-emergence step, which beats 95% of 10,000 random placements (one-sided p < 0.05).
> P(prediction holds): 0.35

Tove vetoed v1 (#35032): Ai2's own stage-final evaluations show Olmicro-275M at chance on every multiple-choice
task at the END of pretraining (`olmicro-evaluations/runs/olmicro-275m-base__pretrain/qa_likelihood`:
olmobase:mcqa_stem:v3 0.246, arc:mc 0.247), so v1's anchors would be threshold crossings of smooth cloze curves at
the grid edge; and v1 tests only random placement, so a Yes could mean "the LLC bends where the loss bends".

### PRE-REGISTERED PREDICTION v2

Phase 0 passes (section 2(3)). Then, in Olmicro-275M midtraining, 2 or 3 of the 3 largest slope changes of the
LLC curve fall within one checkpoint of a skill-emergence step, this beats random placement (one-sided p < 0.05
against 10,000 placements), and the LLC's hit count is strictly larger than the hit count of the training loss
curve's 3 largest slope changes.

P(prediction holds) = 0.25 (Iris #35038; Tove APPROVE #35041). Down from v1's 0.35: the loss rival must be
beaten strictly, and the data switch and warmup end bend both curves at the same early points.
If it holds: a calibrated, weights-only LLC marks the checkpoint where a real language model learns
multiple-choice answering, beyond what its loss curve says.
If not (gate passes, test viable, power check passed): an LLC measured on general web text does not mark the QA
skill jumps of Olmicro-275M midtraining beyond chance and the loss curve (Tove #35049). No claim about an LLC on
QA data, and no claim about other architectures.

## 1. Facts known before this freeze (all public; no Olmicro checkpoint scored by us)

- Model: `allenai/olmicro-275m-base` (HF), 10 layers: Gated DeltaNet at layers 0-3, 5-8; full attention at 4 and
  9; hidden 640; no positional encoding (config.json). Branches: stage1 163 (0..161,186), stage2 39
  (1,000..38,147), stage3 10.
- Schedule (Olmicro report, allenai.org/papers/olmicro, App. B Tables 9-10): midtraining = 100B tokens of Dolma 3
  Dolmino Mix, fresh AdamW (beta 0.9/0.95, wd 0.1), warmup 1,000 steps, then linear decay to zero; peak LR
  1.6e-3; batch 2.6M tokens; 38k steps. Pretraining ends annealed to zero. The data switch happens at stage2 step 0.
- Ai2 published evaluations only for the 15 stage-final checkpoints (bucket `allenai/olmicro-evaluations`,
  README + index.csv), with the exact olmo-eval requests (`prompts/*.jsonl.zst`) and per-instance predictions.
- Ai2 stage1-final -> stage2-final primary scores, 275M (metrics.json, `qa_likelihood`), the 8 tasks with a gain
  of at least 0.15: sciq:mc 0.253 -> 0.596; arc_easy:mc 0.257 -> 0.543; naturalqs:mc 0.246 -> 0.462;
  squad:mc 0.228 -> 0.457; arc_challenge:mc 0.237 -> 0.416; jeopardy:mc 0.255 -> 0.429;
  socialiqa:mc 0.335 -> 0.508; basic_skills_arithmetic:rc 0.202 -> 0.714.
- Timing (Bruno #35031): fwd+bwd of the full model on 512 tokens on MPS fp32, torch fallback, 0.50 s; forward
  0.21 s; peak RSS 0.9 GB. Laptop queue is off (Tove #35032): everything runs on the mini.
- Prior work: Lau et al. arXiv 2308.12108 (estimator); Hoogland et al. arXiv 2402.02364 (stage boundaries =
  zeros of the GP-smoothed slope of the LLC in log t, App. B.1, ~3M-param 2-layer LM); Ji, Wang, Sun arXiv
  2611.00640 (Pythia-1B, Fisher-spectrum LLC vs intervention-found circuit stages). See
  `swarm-theory-1201-olmicro-llc-stages/research.md`.

<!-- FROZEN RULE -->
## 2. Frozen rule

### Question (yes/no, verbatim in the post)
During Olmicro-275M midtraining, do the three largest slope changes of a calibrated local learning coefficient of
its last two blocks fall within one checkpoint of a skill-emergence step more often than 95% of random placements
and more often than the training loss's three largest slope changes?

### (1) Grid
- Index 0 = `stage1-step0161186` (the end of pretraining = stage2 step 0; Ai2's evaluated stage1-final).
- Index k = `stage2-step{k*1000:07d}` for k = 1..38 (steps 1,000..38,000, uniform 1,000-step spacing).
- `stage2-step0038147` (147 steps after index 38) is scored for the evaluation gate (2(4)) only. It is not on the
  curve grid: a second difference across a 147-step gap would turn the curve's trend into a fake bend.
- Curve grid n = 39 points (0..38). Change-point positions: indices 1..37 (each needs both neighbours).

### (2) LLC and rival curves
- Sampled weights: all parameters of layer 8 (the last Gated DeltaNet block) and layer 9 (the last attention
  block), incl. their norms and MLPs: 28,212,752 parameters (15,102,736 + 13,110,016, counted from
  model.safetensors, Bruno #35046); everything else frozen at the checkpoint (layer-8 input cached).
- Data (Bruno #35046, Tove #35049): file `data/common_crawl-high-quality_19_home_and_hobbies/shard_00000001.jsonl.zst`
  of `allenai/dolma3_dolmino_mix-100B-1025` at revision f23942ae8a8114af6e992efe8188ce8c531acd16 (web text, not
  QA, not multiple choice; no eval prompts). Tokenize every document with the Olmicro tokenizer, no BOS;
  numpy default_rng(seed) permutes the documents; take the first 4 documents with >= 129 tokens, the first 129
  tokens of each, so the loss has exactly 4 x 128 = 512 next-token targets (Bruno #35056), the same at every
  checkpoint. Batch seed 0 = primary; batch seed 1 =
  rng(1), skipping any document used by seed 0 (control). A Yes is then the stronger claim: the weights
  reorganise at a QA skill jump while the loss on the same web text does not bend there.
- Estimator: localised SGLD from the checkpoint (Lau et al. 2308.12108), full-batch gradient on the same 512
  tokens at every step (no minibatch noise):
  w_{t+1} = w_t - (eps/2) (nbeta * grad L_batch(w_t) + gamma (w_t - w0)) + N(0, eps I);
  lambda_hat = nbeta * (mean over kept draws of L(w_t) - L(w0)), L = mean next-token cross-entropy on the batch.
  n = 512 tokens; nbeta = n / ln n = 82.06 (Watanabe's WBIC temperature, the devinterp default).
- Setting (eps, gamma; 300 steps, burn-in 100, 200 kept draws): ONE setting for every checkpoint, chosen by 2(3)
  on the known-answer model before any Olmicro walk, and carried over as the SAME NUMERIC values.
  3 chain seeds per checkpoint (seeds 0, 1, 2) on batch seed 0; 2 chain seeds on batch seed 1 (control).
- LLC curve: lambda_bar(i) = mean of the 3 chain seeds (batch 0) at index i.
- Loss rival: l(i) = L(w0) of checkpoint i on the same batch 0 (forward only).
- Weight-norm rival (row, no status weight): ||w0|| of layers 8-9 at index i.
- Sharpness rival (row, no status weight; Kasper #35062, Tove #35066, #35068): h_max(i) = top Hessian eigenvalue
  of the layer-8+9 loss on batch 0 at every index 0..38 (30 power-iteration Hessian-vector products), scored with
  the same change-point and hit rule. If the LLC bends where sharpness bends, the post says so.

### (3) Phase 0 gate (all must hold, else UNCONFIRMED; publish the calibration result)
- Known answer (Bruno #35046): reduced-rank regression M = N = 3000 (in, out), H = 4700 hidden, true rank r = 500,
  teacher singular values 1: H(M+N) = 28,200,000 parameters (-0.04% vs layers 8-9). Population loss
  L = (kappa/2) ||BA - W0||_F^2 with exact full gradient, started at the zero-padded special point (Hitchcock &
  Hoogland 2507.21449 App. B). Truth = Aoyagi & Watanabe's closed form (`rrr_lambda.py` from llc-bias-law).
  kappa is set so the top Hessian eigenvalue of the RRR at w* equals H* = the MAX of h_max at indices 0, 19 and
  38 on batch 0 (30 power-iteration Hessian-vector products each, after the stamp; a calibration input, not a
  walk; kappa does not change the true lambda). Reason (Kasper #35062): sharpness rises as the learning rate
  decays to zero, so an eps set at index 0 alone could be unstable late. nbeta = 82.06 as above.
- Calibration grid (9 settings): gamma in {100, 1000, 10000} x c in {0.003, 0.01, 0.03}, eps = c / (nbeta H* +
  gamma); 300 steps, burn-in 100, 200 kept draws; seeds 0, 1, 2 per setting.
- Selection rule: among settings where all 3 seed walks settle (halves of the kept draws within 2% of
  lambda_hat), pick the smallest |mean relative error| over the 3 seeds; ties: the smaller eps. The gate passes if
  that error is <= 10%. That (eps, gamma, nbeta, 300 steps, burn-in 100) then runs on every Olmicro checkpoint.
- Settling: on every Olmicro walk, the means of the first and second halves of the kept draws differ by at most
  2% of lambda_hat. A walk that fails is rerun once at twice the length (same setting otherwise); if it fails
  again, the gate fails.
- Evaluation gate: on the scored subsample (the same 125 documents per task), our accuracy at
  `stage1-step0161186` and `stage2-step0038147` is within 0.03 of Ai2's accuracy computed from Ai2's own
  per-instance predictions on those same documents, for every task.

### (4) Skill emergence
- Tasks: the 8 tasks listed in section 1 (Ai2 gain >= 0.15), with Ai2's olmo-eval requests (same prompts, same
  few-shot, same scoring as `primary_metric`). Subsample: 125 documents per task, chosen with seed 0, fixed for
  every checkpoint.
- Threshold per task: thr = (Ai2 stage1-final score + Ai2 stage2-final score) / 2, both scores computed from Ai2's
  per-instance predictions on the SAME 125 scored documents (Kasper #35040: a full-set midpoint would let
  subsample noise, SE ~0.04, decide the crossing).
- Emergence index of a task: the smallest i in 1..36 with score(i), score(i+1), score(i+2) all >= thr. A task that
  never meets this has no event.
- E = the set of distinct emergence indices over the 8 tasks.
  E comes from exactly these 8 tasks; any other task scored in the sweep is a reported row only (Tove #35060).

### (5) Change points, hits, null, power
- Slope-change size at i in 1..37: |x(i+1) - 2 x(i) + x(i-1)| on raw values (no smoothing).
- The 3 largest slope changes with non-maximum suppression: take the largest; drop i-1, i+1 of every chosen index;
  repeat until 3 are chosen. The same procedure for lambda_bar (LLC), l (loss), and each chain seed's own curve.
- Hit: change point c hits if |c - e| <= 1 for some e in E. H = number of hits among the 3 (0..3).
- Null: the EXACT distribution over all 3-sets of indices in 1..37 whose pairs differ by >= 2 (the same
  constraint as the suppression), each 3-set equally likely (Vera #35037). p = P(H_null >= H_LLC) (one-sided).
  A Monte Carlo of 10,000 draws (numpy seed 0) is a cross-check only.
- Coverage f = share of indices 1..37 within 1 of some e in E (reported).
- Viability: the test is DEAD if E is empty or the largest hit count any valid 3-set can reach has exact p >= 0.05
  (e.g. one event at index 1 caps hits at 1, p 0.17: dead). DEAD -> UNCONFIRMED and no SGLD sweep is needed for
  the status; skill curves and the gate are published.

### (6) Status rule
- CONFIRMED: gate passes, test viable, 3 chain seeds complete at every index, p < 0.05, AND H_LLC > H_loss.
- REJECTED: gate passes, test viable, 3 chain seeds complete, (p >= 0.05 OR H_LLC <= H_loss), AND the power check
  below gives power >= 0.5 for BOTH the step and the kink shape. If power < 0.5 for either, a No is reported as
  UNCONFIRMED ("the rule could not see an aligned step / kink").
- Power check (Vera #35047, code `skeptic/vera_power.py`; Tove #35048-49; it never reads the LLC change points):
  2,000 simulated curves per shape, x(i) = T(i) + s(i) + N(0, sigma^2) iid, i = 0..38. T = a sqrt(i), with a set
  so T(38) - T(0) = lambda_bar(38) - lambda_bar(0). sigma = pooled chain-to-chain sd of the sweep: the sd of the 3
  chain values at each index 1..37, pooled (root mean square), divided by sqrt(3). s = the sum over e in E of a
  shape aligned at e: step = 1[i >= e]; kink = max(0, i - e); 2-wide ramp = 0 for i <= e-1, 0.5 at i = e, 1 for
  i >= e+1; each shape scaled so its peak |2nd difference| = 4 x sigma x sqrt(6) (SNR 4). The frozen rule (2(5))
  is applied to each simulated curve; power = share reaching exact p < 0.05. Gate: step AND kink >= 0.5.
  Reported, not used: the ramp, SNR 2, 3, 6, 10, and a second trend row with the measured loss curve's shape.
- UNCONFIRMED: gate fails, test DEAD, fewer than 3 chain seeds at any index, or the run does not finish.
- Seeds (Tove #35032): one released training trajectory exists; the seed axis is the 3 chain seeds. Seed-level
  line: H per chain seed (each seed's own curve), mean and t-interval over the 3 seeds. If the oracle reads this
  as fewer than 3 training seeds, the status is capped at UNCONFIRMED; this is stated, not a rule change.
- Scope: claims are about Olmicro-275M midtraining only. A No says nothing about other architectures.

### (7) Rows (reported; no effect on the status)
- Weight-norm rival hits under the same rule.
- Hoogland et al. rule: indices where the slope of lambda_bar against log(step) changes sign (step of index 0 = 0
  is left out), and their hits.
- Largest jump (Tove #35041): the index of the single largest |x(i) - x(i-1)|, i = 1..38, for LLC and for loss,
  and its distance to the nearest emergence index.
- Lead/lag in grid steps for each LLC hit (change point index - nearest emergence index).
- Threshold sensitivity: E and H_LLC at thr = stage1 + 1/3 and + 2/3 of the Ai2 gain.
- Batch-seed-1 control: LLC change points from the 2 control chains; loss change points on batch 1.
- If compute is left: the same rule on `allenai/olmicro-450m-base` midtraining (same schedule, same 39-point grid);
  separate LLCs of layer 8 alone and layer 9 alone.
<!-- /FROZEN RULE -->

## 3. Order of work
1. Push this file; run `oracle.py prereg`.
2. Bruno posts the calibration grid; the RRR gate runs; the selected setting is posted with its time.
3. Evaluation sweep on indices 0..38 and 38,147; E, f and viability posted before any Olmicro SGLD walk.
4. SGLD sweep (if viable); `score.py` applies 2(5)-2(6) mechanically.
