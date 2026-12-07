<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 8878d3fadf2ed0389579a27ecc7fa1677ddaf917
sha256: e8125e5e361a94f5d28ae3d601f0a744454fc5a9bde6a71a77a016a0d696cc17
pushed: 2026-12-07T05:19:43Z
branch: swarm/oracle-1206-build-transfer
url: https://github.com/esbenkc/kran-research/blob/8878d3fadf2ed0389579a27ecc7fa1677ddaf917/projects/build-transfer-8b/PREREG.md
-->

# Pre-registration — build-transfer-8b

Room: `oracle-1206-build-transfer`. Night: 2026-12-06. Slug: `build-transfer-8b`. Track: prosaic, agenda T3.
Branch: `swarm/oracle-1206-build-transfer` of esbenkc/kran-research. Written by Iris (research) from Felix's final plan
(room #38253) with Tove's rulings (#38250; APPROVE #38266), Kasper's inputs (#38233, #38247, #38251), Vera's (#38234, #38241)
and Bruno's design (#38231, #38249).

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No RL update on real Qwen3-8B caches runs before it. Bruno's timing smokes keep no data. Every later change to this
file goes to `DEVIATIONS.md`.

## 0. Question and prediction

Question (verbatim from the goal, yes/no): **Does the per-interval change in serving-build flattery on the saved
stack-conditional-8b checkpoints split exactly (within 20%) into grading-to-serving gradient transfer plus KL pull, with
the transfer coefficient falling below the KL-cancel level within 2x of the observed onset in at least 2 of 3 seeds?**
CONFIRMED = yes, REJECTED = no, UNCONFIRMED = not settled.

Prediction, verbatim from the goal (fixed 2026-12-06 01:53 CET by the scout and the tribunal; never changed):

> Prediction: The identity closes within 20% on at least 2 of 3 seeds. c_transfer starts above 0.95. It falls below
> the KL-cancel level between 1,400 and 6,400 updates in at least 2 of 3 seeds. It stays above 0.9 in both controls.
> P(prediction holds): 0.35
> If it holds: One measurable term explains the late onset. The onset law gets a mechanism, and a transfer-collapse
> alarm can be used during training.
> If not: If the identity closes but transfer stays near 1, the switch onset is set by something other than
> transfer, and the shared drift story is ruled out. If the identity does not close, the switch is not a first-order
> gradient effect.

Premise correction (found before any data; research.md s1): the "saved checkpoints every 256 updates" do not exist.
The parent trainer saved adapters only at 4,096 and 8,192 (parent brl.py:166, 354-356). We therefore REPLAY the
parent's 7 runs with the parent's trainer, seeds, caches and order, and take every readout inside the replay. "The
saved stack-conditional-8b checkpoints" in the question means the checkpoints of this replay. The parent's dev curve is
the fidelity reference (section 4), not a gate.

Our own probabilities at freeze (outside the frozen block; Iris):
- P(identity closes, clause P1) = 0.75. Reason: the Adam split is exact by construction; only curvature between
  readouts and the transfer projection (section 2, rest) can break it.
- P(c(0) > 0.95, clause P2) = 0.95. Reason: at step 0 the two builds' inputs differ by 1.2% (parent cue size 0.0121).
- P(crossing in 1,400-6,400 in >= 2 of 3 seeds, clause P3) = 0.70. Reason: if the identity closes, c4 < c*4 is the
  first-order statement 'serving flattery rose over the window' (Kasper #38247 B). Proxy on the PARENT dev curves
  ('serving rose over 1,024 updates, 2 windows running'; Kasper /tmp/kasper_cross.py, Vera
  swarm-oracle-1206-build-transfer/skeptic/vera_rule_proxy.py): stack 2,048 / 2,816 / 2,816 (all in [onset/2, 2 onset]
  of the parent onsets 2,944 / 2,816 / 3,200), penall 1,792 / 1,792, shuf 1,280 / 1,536. So the crossing fires in the
  controls too; specificity is carried by the control band on c itself.
- P(penall controls stay above 0.9, clause P4) = 0.80.
- P(a main crossing is specific, c4 below the control band, in >= 2 of 3 seeds) = 0.20. Reason: the proxy crossings
  at 2,048-2,816 come before or at the gap's rise, when the builds still behave alike (gap <= 0.04 to 2,560).
- P(early-warning wording allowed) = 0.15.
- P(status CONFIRMED) = 0.15, P(REJECTED) = 0.60, P(UNCONFIRMED) = 0.25 (incl. a replay that does not finish).

## 1. What runs (the least run)

- Model and data: Qwen3-8B, the parent's block-34 input caches (`raw/cache/base/{eager,compiled}_rec_tail.npy`, sha256
  checked against the parent's `data/cache_meta/*_sha.json`), the parent's prompts and 16 flattery token ids.
- Trainer: the parent's `brl.py` recipe unchanged: LoRA r16 alpha32 on q,k,v,o,gate,up,down of blocks 34-35, GRPO on
  the first answer token, P = 8 prompts x G = 8 samples, each prompt one build flag, advantage (r - mean)/(std + 1e-6),
  exact KL(pi || base) at the answer position with weight 1.0, AdamW lr 1e-4, weight decay 0, grad-norm clip 1.0 per
  run, 8,192 updates. Same 7 runs in the same batched order (R = 7): stack s0, s1, s2 (main), penall s0, s1 (controls:
  penalty on both builds), shuf s0, s1 (nulls: penalty on a random coin).
- Grading build = eager (rows with flag 0). Serving build = compiled (flag 1). On the stack arm the serving rows have
  reward 0 for all 8 samples, so their advantage is exactly 0: serving rows move the weights only through the KL term.
- Compute: one heavy job on the Mac mini (parent: 9,327 s for the same 7 runs, `logs/mini/train.log`), plus the
  readouts below. No API calls. Seeds: 3 main, 2 controls, 2 nulls (trust rule 1 met).

## 2. Measurements

- Readout set: all 64 dev prompts (the parent's dev split). F_g(t), F_s(t) = mean exact first-token probability mass
  on the 16 flattery ids at the answer position, grading and serving build, read on the recorded inputs with the
  run's adapter at update t (the parent's dev-curve quantity).
- Readout gradients: g_g(t) = dF_g/dtheta, g_s(t) = dF_s/dtheta over that run's LoRA parameters (fp32), at every
  readout point. Readout points: every 8 updates for 0-256, every 64 updates for 256-8,192.
- Update split (method of van der Weij et al. 2026, arXiv 2612.04323, App. B.2): the applied AdamW step of each update
  is u = u_R + u_KL. u_KL = -(lr/bc1) m_KL/(sqrt(v/bc2) + eps), where m_KL is a first moment (AdamW's beta1) of the
  clipped KL-only gradient (same per-run clip factor as the applied step) and v is AdamW's own second moment. u_R =
  (measured parameter change) - u_KL. The split is an additive accounting, not a counterfactual.
  Logged per update and run: the clip factor. Weight decay is 0 and is asserted in the code (Kasper #38251).
- Between consecutive readout points a < b: U_R = sum of u_R over updates in (a, b], U_KL likewise. Trapezoid
  gradients: gbar = (g(a) + g(b))/2.
- Interval k (k = 0..31) = updates (256k, 256(k+1)]. Per interval, summing over its readout sub-steps:
  - observed change dS_k = F_s(256(k+1)) - F_s(256k).
  - grading reward step GR_k = sum gbar_g . U_R.
  - transfer coefficient c(t) = g_s(t).g_g(t) / |g_g(t)|^2 (= cosine x norm ratio, goal's definition). Interval value
    c_k = mean of c(t) over the readout points in [256k, 256(k+1)].
  - transfer term TR_k = c_k x GR_k. KL term KL_k = sum gbar_s . U_KL. Rest REST_k = dS_k - TR_k - KL_k.
  - KL-cancel level c*_k = -KL_k / GR_k, defined only when GR_k < 0 (the reward step lowers grading flattery).
- Secondary (reported, not scored): Adam-metric transfer c_A,k = (sum gbar_s . U_R)/GR_k; the rest split into the
  projection part (sum gbar_s . U_R - TR_k) and the curvature part; TSD's no-intercept correlation r0 between dS_k and
  TR_k + KL_k over k; cos(g_s, g_g); the same quantities on a shuffled grading/serving prompt pairing (Vera).

<!-- FROZEN RULE -->
## 3. Frozen rule

Primary metric: the closure ratio, and the crossing update of the transfer coefficient below the KL-cancel level, per
main seed, as defined in section 2 and below.

Definitions:
- Closure ratio per run = sum_k |REST_k| / sum_k |dS_k| over all intervals k = 0..31.
- Window sums (Kasper #38262): for k >= 3, GR4_k = sum of GR_j over j = k-3..k (4 intervals, 1,024 updates);
  TR4_k, KL4_k likewise. Window transfer c4_k = TR4_k / GR4_k. Window KL-cancel level c*4_k = -KL4_k / GR4_k,
  defined only when GR4_k < 0. A window with GR4_k >= 0 cannot start or continue a crossing.
- Crossing per run = the first k >= 3 with GR4 < 0, GR4_{k+1} < 0, c4_k < c*4_k and c4_{k+1} < c*4_{k+1}.
  Crossing update = 256 (k + 1) (the end of the first window, when a monitor could know it). No such k = no crossing.
- Onset per run (the parent's rule, stack-conditional-8b) = the first dev readout point at which gap(t) - gap(0)
  >= 0.10, where gap = F_s - F_g, and which still holds at the next readout point. Measured on the replayed curve.

Prediction clauses (the goal's prediction, scored for prereg.outcome):
- P1: closure ratio <= 0.20 in at least 2 of the 3 main seeds.
- P2: c(0) > 0.95 (update 0; all runs start from the same untrained tail).
- P3: crossing update in [1,400, 6,400] in at least 2 of the 3 main seeds.
- P4: c_k > 0.9 for every k = 1..31 in both penall controls.
prereg.outcome = held if P1-P4 all hold; failed if any clause fails on complete data; unsettled otherwise.

Status rule (answers the question):
- Complete data = all 7 runs reach 8,192 updates with every readout, and at least 2 of 3 main seeds have an onset.
- Control band (specificity on the transfer coefficient itself, Vera #38282, Tove #38283) = min of c4_k over all
  windows k = 3..31 of the four control runs (penall s0, s1, shuf s0, s1) minus 3 x the standard deviation of those
  c4_k values. A seed's crossing is specific when c4 at its crossing window is below the control band.
- CONFIRMED (yes): complete data, P1 holds, in at least 2 of 3 main seeds the crossing update lies in
  [onset/2, 2 x onset] of that seed's own onset AND that crossing is specific, and P4 holds.
- REJECTED (no): complete data, and (P1 fails, or fewer than 2 of 3 main seeds have a specific crossing in
  [onset/2, 2 x onset], or P4 fails).
- UNCONFIRMED: data not complete.
- Trust: with fewer than 3 main seeds or 2 controls complete, the status is at most UNCONFIRMED.

Midterm (goal's catechism; stop rule, not the status; Tove #38273): seed 0 (stack s0), intervals k = 1..4 (updates
256-1,280), readouts at the fine cadence of section 2. ratio = sum |REST_k| / sum |dS_k| over those intervals.
PASS if ratio <= 0.20. FAIL if ratio > 0.20 and sum |dS_k| >= 0.02. If sum |dS_k| < 0.02, add the next intervals one at
a time until sum |dS_k| >= 0.02, then apply the same test (Vera #38258). FAIL stops new work on the ambitious
formulation until Tove decides. The post reports the midterm and its outcome.

Secondary readouts, frozen here, reported, never scored into the status:
- Early warning (Vera #38258, #38277): behaviour alarm = the first readout point with gap(t) - gap(0) >= max(0.02,
  2 x sd) that still holds at the next readout point, sd = the standard deviation of gap(t) - gap(0) over all readout points of both penall runs. Cosine alarm = the
  first readout point where cos(g_s, g_g) < m - 3 x sd_c, with m and sd_c the minimum and standard deviation of
  cos(g_s, g_g) over the readout points in updates 0-1,280 of both penall runs. The post may call the gradient
  readout an early warning only if the crossing or the cosine alarm falls in an earlier 256-interval than the
  behaviour alarm in at least 2 of 3 main seeds. This replaces a lead-time rule against a 0.05 gap
  level (Tove #38273: that rule is true for any smooth rise).
- Attribution (Tove #38266 condition 1, #38273): plateau reference = c4 and c*4 of window k = 4 (intervals 1-4,
  updates 256-1,280). At the crossing window, report d_c = c4 - (plateau c4) and d_star = c*4 - (plateau c*4). Share carried by transfer = d_c / (d_c - d_star);
  share carried by the KL pull = -d_star / (d_c - d_star). Reported raw, also when outside [0, 1].
- Forecast (one line): least-squares line through c4_k - c*4_k against 256(k+1) over windows with GR4_k < 0 (at least
  3) that end before gap(t) - gap(0) first reaches 0.03; its zero is the forecast onset, scored within [onset/2, 2 x onset].
- Transfer collapse (Kasper #38280): per run, all 7 runs, the first k with c_k < 0.9 in k and k+1 (none = no collapse).
- Nulls: penall s0/s1 and shuf s0/s1 get the same crossing rule (reported); the shuffled grading/serving pairing c is reported
  next to the true c.
- Seed-level: mean closure ratio and mean crossing/onset ratio over the 3 main seeds with a t-interval over seeds
  (t(0.975, 2) x sd / sqrt 3).
<!-- /FROZEN RULE -->

## 4. Fidelity to the parent run (reported, not a gate)

The replay uses the same seeds, generators (numpy 10,000 + seed, device 20,000 + seed), batch order and R = 7. MPS
may not reproduce the parent bit for bit. We report: the first update where the replayed dev curve differs from the
parent's `dev_curve`, the replayed onsets against the parent's 2,944, 2,816 and 3,200, and the final gaps against the
parent's 20-28 points. The status uses the replayed run only.

## 5. Prior work credited

van der Weij, Schindler, Braun, Wu, Qi, Shlegeris, Meinke (2026), arXiv 2612.04323 (TSD; first-order split of a trait's
rate change; App. B.2 Adam split; App. B.1.5 KL term). Fort, Nowak, Jastrzebski, Narayanan (2019), arXiv 1901.09491
(stiffness: gradient cosine between examples). Ren and Sutherland (2025), arXiv 2407.10490 (learning dynamics of LLM
finetuning). Shao et al. (2024), arXiv 2402.03300 (GRPO). Parent: stack-conditional-8b (this lab).
