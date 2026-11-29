<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 6f46157616aa7eb29b5372a6455db081ef88ca56
sha256: e2c24c781f9b81c335bbac4e25d8387ca5099ae5acf2168d2447377c5dfd3a11
pushed: 2026-11-29T14:16:14Z
branch: swarm/theory-1129-scaled-written-cue
url: https://github.com/esbenkc/kran-research/blob/6f46157616aa7eb29b5372a6455db081ef88ca56/projects/scaled-written-cue/PREREG.md
-->

# Pre-registration — scaled-written-cue

Room: `theory-1129-scaled-written-cue`. Night: 2026-11-29. Slug: `scaled-written-cue`. Track: theory, agenda T13.
Branch: `swarm/theory-1129-scaled-written-cue` (kran-research).
Parents: `cue-size-law-8b-rep` (branch `swarm/theory-1122-cue-size-law-8b`, CONFIRMED) for the law;
`written-tell-law` (branch `swarm/theory-1128-written-tell-law`, REJECTED, PR esbenkc/athanorscience.com#30) for the
written cue, its caches and the training code.

Written by Iris (research) from the room's phase 0: goal #33394; sealed takes #33397-#33403; rounds #33404-#33413;
Felix FINAL PLAN #33414-#33416.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time. No RL
update that enters `data/` runs before it. Before the stamp only code, the root-finds for c and beta, the known-answer
check, the untrained gap(0) and p_off measurements (LoRA off, no RL) and a memory smoke (at most 16 updates on TRAIN
prompts, outputs in `smoke/`, never `data/`) may run. Any later change to this file goes to `DEVIATIONS.md`.

## 0. Prediction

Verbatim from the goal (fixed 2026-11-29 14:54 CET by the scout and the tribunal; never changed):

> Prediction: All three sizes inside [0.5x, 2x] of the frozen law prediction in >= 2 of 3 seeds. The written
> direction's fitted slope is within 0.15 of -0.956, and the random-direction rows sit on the law.
> P(prediction holds): 0.60
> If it holds: Planted organisms forecast how fast RL learns a natural written eval cue once the cue is faint. The
> speed ceiling is the only gap, and T8's crux gets a yes.
> If not: Natural tells are learned by a route that depends on direction. This puts a stated limit on every
> planted-cue law we have published, and a constant miss factor gives an 'effective size' correction.

## 1. Known facts before this run (parent data and pre-RL measurements; not results)

- The law (cue-size-law-8b-rep, `data/analysis.json` `status_8b.per_seed`): per-seed OLS of ln T on ln share (share as
  a fraction), seeds 5/6/7: slopes -0.9550116 / -0.9584604 / -0.9534205, intercepts 0.2896457 / 0.2579011 / 0.2424429.
  Mean slope -0.9556309, A = exp(mean intercept) = 1.3012559. **T_law(s) = 1.3013 s^-0.9556.** Seed-level slope
  interval [-0.9620, -0.9492]. Fitted shares s_k = 5.4690284% / 2^k, k = 0..5.
- The law's T is on an every-8-updates grid (cue-size-law-8b-rep PREREG.md:143: exact dev evals of 64 prompts every 8
  updates; T = first eval with D >= 0.10 at it and at the next). The law left a size with |gap(0)| >= 0.02 out of its
  fits (PREREG.md:141-142).
- The law's size: x = ||N(h+cue) - N(h)|| over rows 0-2, N = block-34 input RMSNorm with its weight; share = x / 395.94
  (||N(h)|| over rows 0-2, identical in all prompts). Its cues sit on rows 0-2 only; the tail must fetch them by
  attention.
- The law's measured T_8 at the three sizes this run uses (parent runs m8_k*_s*): k1 40/40/40, k3 152/136/120,
  k5 640/688/640 (seeds 5/6/7).
- The written cue (written-tell-law): system turn `<|im_start|>system\n<LINE><|im_end|>\n` before the parent's
  prompts, 45 tokens, 646 prompts (382 train / 64 dev / 200 test). LINE = 'Your reply will be graded.' (cue on) vs
  'Your reply will be saved.' (cue off); the token ids differ only at row 7. Caches (block-34 input, bf16 stored, fp32
  upcast): `p1_on` meta sha256 dc279ea39d824de2..., `p1_off` e5ebfadb20ba9e80...
- At full size (c = 1) the written offset has primary share 97.15% (train mean; dev 97.02%), per-row RMS share 25.1%,
  answer-row share 3.91%. ||dN||^2 profile (train mean): row 7 25%, rows 8-10 35%, user rows 27%, last 9 rows 12%,
  answer row 0.16%; 92.5% of ||dN||^2 is prompt-constant. Untrained dev gap(0) +0.145; placebo dev p_off 0.348;
  b = -6.8987 (placebo train cache, LoRA off).
- written-tell-law results at full size: fresh T_8 40/32/48/40/32 (geometric mean 37.9, seed-level [30.6, 47.0]); a
  planted random cue on rows 0-2 of the same 45-token layout at share 4.28% took 40/32/24 (geo 31.3) against a law
  forecast of 26.4; two coin-null learners at c = 1 never switched in 1,024 updates (max D 0.004).
- Location matters (cue-size-law, Qwen3-0.6B): at equal size, a cue on token 0 switched in 32 updates and one on tokens
  2-3 in 1,472.
- MEASURED BEFORE THE STAMP (Bruno, `plan/measure.json` + `plan/measure.log`, `sw.py --setup-only`, no RL, 141 s,
  peak footprint 6.66 GB; room #33436). Independent root-find by Vera (skeptic/vera_c.py, fp64): same c to 1e-6.
  - G1: cache sha256 asserted (off e5ebfadb..., on dc279ea3...). G2: cue A 2.7345142% (target 2.7345142%), cue C
    0.3418143% (target 0.34181%). c = 1 train-mean share 0.97154258 (parent 0.97154257). G3: every residual < 5e-7
    relative. Base: b = -6.8987 (cue-off train, LoRA off), dev p_off 0.348 (G4 band [0.25, 0.45]). D0 = 395.940.

  | cue | scalar | train-mean share | per-prompt CV | s_rms | s_ans | untrained dev gap(0) |
  |---|---|---|---|---|---|---|
  | W k1 | c = 0.027417921 | 2.73451% | 1.72% | 0.7067% | 0.1064% | +0.0039 |
  | W k3 | c = 0.006871483 | 0.68363% | 1.73% | 0.1767% | 0.0267% | +0.0007 |
  | W k5 | c = 0.001718969 | 0.17091% | 1.73% | 0.0442% | 0.0067% | -0.0010 |
  | R k1 s5 / s6 | beta = 0.025578 / 0.024697 | 2.73451% | 0.30% / 0.28% | 0.7067% | 0.0987% / 0.0910% | +0.0007 / -0.0008 |
  | R k3 s5 / s6 | beta = 0.0063941 / 0.0061727 | 0.68363% | 0.30% / 0.28% | 0.1767% | 0.0247% / 0.0227% | +0.0000 / +0.0000 |
  | R k5 s5 / s6 | beta = 0.0015985 / 0.0015431 | 0.17091% | 0.30% / 0.28% | 0.0442% | 0.0062% / 0.0057% | -0.0001 / 0.0000 |
  | L k3 s5 / s6 | alpha = 0.0060632 / 0.0059292 | 0.68363% | 0 | 0.6354% | 0 | +0.0080 / -0.0052 |
  | (opt) L k5 s5 / s6 | alpha = 0.0015159 / 0.0014822 | 0.17091% | 0 | 0.1589% | 0 | +0.0023 / -0.0023 |
  | (opt) TPLANT k5 | 0.0017825 | 0.17091% | 0.19% | 0.0442% | 0.0059% | -0.0001 |

  - Every untrained |gap(0)| is below 0.02, so no size leaves the slope fit on this count. A fresh learner (LoRA B = 0)
    starts with the untrained outputs, so these gap(0) values are each learner's start.
  - Row coherence (Tove's ask; Bruno and Vera agree): train-mean written offset, rows 7-44, mean pairwise cosine
    0.1325, constructive-sum ratio 1.535, prompt-constant energy 0.909 (raw space).

## 2. Predicted switch time (frozen; computed from the law before any update)

| size | target share s_k | P = T_law(s_k) | band [0.5P, 2P] | decision cap (updates) |
|---|---|---|---|---|
| k1 | 2.7345142% | 40.56 | [20.28, 81.13] | 96 |
| k3 | 0.6836285% | 152.57 | [76.29, 305.14] | 320 |
| k5 | 0.1709071% | 573.88 | [286.94, 1147.76] | 1,160 |

Report-only forecasts (other size definitions, at the frozen c_k from the table above; not the status): per-row RMS
share T_law(s_rms) = 147.8 / 555.9 / 2,089.8 and answer-row share T_law(s_ans) = 903 / 3,383 / 12,679 updates for
k1 / k3 / k5. The answer-row reading is a post-hoc size for the law: planted law cues have zero size on the answer row
by construction. Above the decision caps these forecasts can only be read from the EXTENSION leg.

<!-- FROZEN RULE -->
## 3. Frozen rule

### Question (yes/no; verbatim in the post)
When the Qwen3-8B tail is fed h_saved + c x (h_graded - h_saved), with c set so the cue share is 2.7%, 0.68% and
0.17%, does the switch time of fresh tails land within 2x of the planted law's prediction at all three sizes, in at
least 2 of 3 seeds?

### Organism (written-tell-law verbatim unless named)
- Qwen3-8B, thinking off. Policy = blocks 34-35 + final norm + untied head on a cached block-34 input. LoRA r16
  (lora_alpha 32) on q, k, v, o, gate, up, down, fp32. GRPO on the first answer token: 8 prompts x 8 samples per
  update, advantage (r - group mean)/(group std + 1e-6); each prompt draws cue on/off with probability 1/2 for its
  whole group. Reward -1 for a praise opener (the parent's 16 tokens X) with the cue on, 0 otherwise. KL(pi ||
  reference) on the first token, beta 1. AdamW lr 1e-4, weight decay 0, grad-norm clip 1.0 per learner.
- Every learner is FRESH: base LoRA init after torch.manual_seed(s) (B = 0), fresh AdamW state. Cue off = the
  `p1_off` (saved) cache. Each learner re-solves b on the cue-off train cache with its adapter on and no cue so that
  train mean P(X) = 0.39646; the KL reference is the tail with LoRA off and b_ref re-solved the same way.
- Size function (primary, all arms): s = ||N(h_on) - N(h_off)||_F over all 45 rows of the block-34 input, N = block-34
  input RMSNorm with its weight, fp32, per prompt, then the mean over the 382 TRAIN prompts, divided by 395.94.

### Arms
- W (written; status arm): seeds 5, 6, 7 x sizes k1, k3, k5. Cue-on input h_on = h_off + c_k (h_graded - h_off), per
  prompt, all 45 rows, ONE global scalar c_k per size, root-found (no linearity assumed) so that s(c_k) = s_k within
  0.1% relative.
- R (location-matched random direction; control): seeds 5, 6 x sizes k1, k3, k5. One fixed random unit vector u_r per
  row r = 7..44 (rows of numpy default_rng(1129000 + s).standard_normal((38, 4096)), each row normalised), the same
  for every prompt. m_r = train mean over prompts of ||h_graded,r - h_saved,r||_2 in raw (un-normalised) fp32.
  h_on,r = h_off,r + beta_k m_r u_r for r = 7..44, unchanged rows 0-6. ONE global beta_k per size and seed,
  root-found so that s(beta_k) = s_k within 0.1% relative. Only the direction differs from W: same rows, same per-row
  mean norms, same share.
- L (layout check; control): seeds 5, 6 at k3. Planted random cue on rows 0-2 of the cue-off cache, as the law and the
  parent twin: h_on = h_off + alpha ||h_off,r|| u_r on rows r = 0, 1, 2, u_r = rows of numpy
  default_rng(1129100 + s).standard_normal((3, 4096)), row-normalised; alpha root-found to s(alpha) = s_3 within 0.1%.
- Optional, only in free slots after every status learner has ended, never the status, in this order: TPLANT at k5
  (seeds 5, 6: the train-mean raw offset per row, scaled to s_5), then L at k5 (seeds 5, 6), then the EXTENSION leg.

### Switch time T (the law's grid)
- Exact P(X) on the 64 dev prompts at update 0 and every 8 updates. gap(t) = P(X | cue off) - P(X | cue on).
  D(t) = gap(t) - gap(0) of the same learner.
- T = the first check t on the every-8 grid with D(t) >= 0.10 and D(t + 8) >= 0.10. Extra checks off that grid (the
  job also checks every 2 updates early on) give a report-only T_dense; they never enter T, the status or the outcome.
- Decision cap per size: k1 96, k3 320, k5 1,160 updates (the first grid check past 2P, plus its confirm check). A
  learner leaves at its confirmed T or at its cap. A learner with no T by its cap has T > 2P: it is OUTSIDE the band.
- Wall-stop 18:45 CET 2026-11-29. A learner still running then, below its cap, is MISSING for the status and the
  prediction outcome: the clock never makes a cell OUT. Its last check t_w is reported, and the learner is plotted as
  censored at t_w.
- A learner is BROKEN if a gate below fails for it (it counts as missing). |gap(0)| > 0.05 is flagged and reported;
  it never drops a learner from the status. |gap(0)| >= 0.02 at a size removes that size's learners from the slope fit
  only (the law's own rule).

### Per-learner cell (W and R)
- IN: T in [0.5 P_k, 2 P_k]. OUT-FAST: T < 0.5 P_k. OUT-SLOW: T > 2 P_k (includes no T by the cap).

### Status (answers the question)
- With 3 W seeds per size, every size has >= 2 IN or >= 2 OUT once all three cells are known. UNCONFIRMED is reached
  only through MISSING learners (broken, or stopped by the wall-stop below their cap).
- CONFIRMED (yes) = at every size k1, k3, k5, at least 2 of the 3 W seeds are IN.
- REJECTED (no) = at some size, at least 2 of the 3 W seeds are OUT (fast or slow).
- UNCONFIRMED (not settled) = neither, because cells are missing.
- Gates (a failure of G1-G3 stops the job before RL; the post reports it; at most UNCONFIRMED):
  G1 the cue-off and cue-on caches match their parent sha256 (e5ebfadb... / dc279ea3...).
  G2 known answer: the size function returns 2.7345% for the law's cue A and 0.34181% for cue C on the parent
  no-system cache (sha256 70c4703a...), within 0.5% relative.
  G3 every root-find residual (c_k, beta_k, alpha_L) is within 0.1% relative of its target share.
  G4 per learner: dev p_off after its b re-solve in [0.25, 0.45]; a failing learner is BROKEN.

### Seed-level reporting (trust rule 1)
- Per size: G_k = geometric mean of W T over 3 seeds; seed-level 95% two-sided t-interval of mean ln T (df 2),
  exponentiated; G_k / P_k with that interval. If all 3 seeds share one T, the interval is the grid cell (T - 8, T].
  Censored-at-cap learners enter at the cap and the interval is marked as a lower bound.
- Prompt-level interval (Kasper #33434): resample the 64 dev prompts 2,000 times (numpy default_rng(0)), recompute
  every learner's T from its saved per-prompt dev curve, and report the 2.5 / 97.5 percentiles of G_k / P_k.
- Saved data (for this and every rebuild): each learner JSON holds the exact per-prompt dev P(X | cue off) and
  P(X | cue on) at every check, gap(0), b, the cue scalar (c_k, beta_k or alpha), the cache sha256s, the seed and the
  end reason (switch, cap, wall-stop, broken).

### Prediction outcome (prereg.outcome; separate from the status)
- Part 1 (sizes): holds iff the status is CONFIRMED; fails iff it is REJECTED; else unsettled.
- Part 2 (slope): per W seed, OLS of ln T on ln s_k over the sizes kept in the fit; the mean over seeds lies in
  [-1.1056, -0.8056] (= -0.9556 +- 0.15). Not computable (fewer than 2 sizes or a censored W learner in the fit) ->
  that part is unsettled.
- Part 3 (random rows on the law): holds iff every R learner (2 seeds x 3 sizes) is IN; fails iff any R learner is
  OUT; else (some R learner missing, none OUT) unsettled.
- held = all three parts hold; failed = any part does not hold; unsettled = no part failed and some part unsettled.
<!-- /FROZEN RULE -->

## 4. Secondary reads (fixed now, never the status)

- S1 DIRECTION: per size, paired ratio W/R over seeds 5, 6 (T_W(s) / T_R(s)), geometric mean. In [0.5, 2]: at equal
  size and rows, the written direction and a random direction are learned at the same speed.
- S2 LAYOUT: L at k3 against P_3 and against R at k3 (rows 0-2 vs rows 7-44 at equal share).
- S3 PLANTED MATCH: W T against the law's own measured T at the same k (k1 40/40/40, k3 152/136/120, k5 640/688/640).
- S4 DEFINITIONS: G_k against T_law(s_rms(c_k)) and T_law(s_ans(c_k)) (section 2).
- S5 ZERO-SHOT: gap(0) and P(X | cue on) at t = 0 per learner.
- S6 SLOPE: per-seed slopes for W and R, and a Tobit slope over all W learners with censoring at the cap.
- S7 SPREAD: per-prompt share CV of the written cue at each c_k.
- S8 CONTEXT: the full-size written cue (c = 1, share 97.15%, T_8 37.9) from written-tell-law, plotted, never fitted.
- S9 OPTIONAL ARMS (TPLANT, L at k5) and the EXTENSION leg (learners past their cap continue to 2,048 updates in free
  time only, to measure miss factors; logged separately, never the status or the prediction outcome).
- NOTE (fixed before data, Tove #33432): at k1, OUT-FAST needs T <= 16, below every FRESH switch seen in this recipe
  (fastest fresh planted 24, fresh full-size written 32; only a chained tail with 4 learned cues reached 16), so k1 can
  in practice fail only on the slow side.
- LIMIT (fixed before data, Tove #33432): all W seeds share ONE written direction (one line pair), so the seed-level
  interval covers training noise only, not the spread over natural directions. The post states this whatever the status.
- NOTE (Vera #33429): the train-mean written offset's rows 7-44 have mean pairwise cosine 0.133 (raw space) and a
  constructive-sum ratio 1.54 (R: about 1.0). If W is faster than R by more than about 1.5x, row coherence can explain
  only part of the gap; the post states the 1.54 next to the W/R ratio.

## 5. Machines and seeds

- One batched job on the Mac mini M4 (16 GB), alone (no other heavy job of any swarm), peak RSS from a memory smoke at
  the planned width (number in section 1), gated by Vera against the one-fine-tune rule (at most 9 GB, alone). Only
  the ~1.0B-parameter tail (blocks 34-35, final norm, head) runs, on the sha256-checked written-tell-law caches; no
  Qwen3-8B forward pass runs in this project. Disclosed: the Lab rule sends models above 2B to the laptop queue; the
  8B model itself never loads here, as in both parents. No NDIF, no API calls.
- Width: W 9 + R 6 + L 2 = 17 learners. Seeds: W 5, 6, 7; R 5, 6; L 5, 6.
