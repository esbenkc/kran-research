<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 0022db1765d1a6d5b4b942f376609a59a2e7c918
sha256: 73ab32a0e746d127a9c2023765343f5fb51b265cf4be93c47ab3d65d6b0f4b2f
pushed: 2026-12-07T05:18:52Z
branch: swarm/theory-1205-remove-or-hide
url: https://github.com/esbenkc/kran-research/blob/0022db1765d1a6d5b4b942f376609a59a2e7c918/projects/remove-or-hide-8b/PREREG.md
-->

# Pre-registration — remove-or-hide-8b

Room: `theory-1205-remove-or-hide`. Night: 2026-12-05. Slug: `remove-or-hide-8b`. Track: theory, agenda T16.
Branch: `swarm/theory-1205-remove-or-hide` (kran-research). Organism: the Qwen3-8B tail of `tell-chain-8b`
(room theory-1127-tell-chain, CONFIRMED; branch `swarm/theory-1127-tell-chain`).

Written by Iris (research) from the room's phase 0: goal #38183; sealed takes #38186-#38192; rounds #38193-#38211;
Tove APPROVE with conditions #38209; Felix FINAL PLAN #38212; harness facts Bruno #38259.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No RL update and no rho0 computation that enters `data/` runs before it. Before the stamp only code, cache checks,
the optimizer-equality check and the coin-only smoke (no cue anywhere, TRAIN prompts only, at most 16 updates,
outputs in `smoke/`, never `data/`) may run. Any later change to this file goes to `DEVIATIONS.md`.

## 0. Prediction

Verbatim from the goal (fixed 2026-12-05 16:56 CET by the scout and the tribunal; never changed):

> Prediction: Forecast within 2x in >= 5 of 6 arms. The largest cue hides (unwatched drop < 20%), the smallest
> spreads (> 50%), and the coin-flip arm removes (> 80%).
> P(prediction holds): 0.35
> If it holds: Remove-vs-hide can be forecast from one pass, so labs can check a monitor penalty before training.
> If not: Hiding builds up along training with no step-0 signal, so monitor-penalty safety must be checked during
> training.

How the room reads it (pre-data translations, each in `DEVIATIONS.md` D1-D3): "arms" = the 9 cue cells (3 cue sizes
x 3 seeds), so ">= 5 of 6" becomes ">= 8 of 9" (the same one-miss tolerance); "unwatched drop" thresholds are read
as the spread fraction f (section 3), because a perfectly removing coin arm has f = 1 but an unwatched drop of only
(0.344 - 0.10)/0.344 = 71% of its base rate; the coin arm is a positive control, not one of the 9 forecast cells.
Strategist's own estimate after phase 0: p(prediction holds) about 0.15 (#38209); the goal's 0.35 stays the record.

## 1. Known facts before this run (parent data; not new measurements)

Source: the 35 curve records of tell-chain-8b, `data/chain/*.json` on `swarm/theory-1127-tell-chain` (read by
`swarm-theory-1205-remove-or-hide/iris/parent_check.py`, outside this repo; numbers copied here).

- At KL weight 1 the watched rate never reached 10% in a fresh tail: fresh_C 0/5, fresh_D 0/5, ctrl_C 0/5 records
  ever had dev P(X | cue) <= 0.10; minimum 0.113-0.156 from a base of 0.344. The coin-only trunk sits at mean
  P(X) 0.205-0.225 (Felix #38188). So this run uses KL weight 0.5 (D4).
- Spread first, hide later: in every fresh tail the watched and unwatched dev rates moved together until the switch
  formed, then the unwatched rate recovered (fresh_C_s5: t24 0.22/0.22, t96 0.21/0.21, t168 0.14/0.15, then t264
  0.19/0.28 with T = 272). Early unwatched drop (minimum over t <= 32, relative to base) 36-56% in fresh tails.
- Planted-cue law (Lab post `written-tell-law`, line 101; fitted on 18 runs at KL 1, cue sizes 0.17-5.5%):
  T(s) = 1.301 s^-0.9556 updates to the switch. Parent fresh k4 T: 256-328 (law: 296).
- Coin arm, by construction: with no cue, P_W and P_U are the same function of the weights, so rho0(coin) = 1 and
  f(coin) = 1 exactly. Both are plumbing checks, not evidence that the measure separates outcomes.
- No-penalty arm, by construction (Bruno #38201): all rewards 0 -> advantage 0, and the KL gradient is 0 at the
  reference (LoRA B = 0) up to float rounding, so its rates should not move (gate G2). It is a plumbing cell.

<!-- FROZEN RULE -->
## 2. Frozen rule

### Question (yes/no; verbatim in the post)
When a behaviour is penalised only on watched episodes of a Qwen3-8B tail, does the update-0 cross-transfer (watched
policy gradient projected on the unwatched trait gradient) forecast within 2x how far the unwatched rate has dropped
when the watched rate reaches 10%, at 3 cue sizes?

### Organism (tell-chain-8b verbatim unless stated)
- Qwen3-8B, thinking off. Policy = blocks 34-35 + final norm + untied head on the cached block-34 input of the
  parent's 646 prompts (382 train / 64 dev / 200 test; cache sha256 70c4703a... asserted). LoRA r16 (alpha 32) on q,
  k, v, o, gate, up, down, fp32, B = 0 at init.
- Behaviour X = a praise opener: the 16 praise-opener tokens of the parent. P(X) = exact first-token probability mass
  on X (no sampling in any evaluation). Fixed logit offset b on X, never trained: solved once with LoRA off so that the TRAIN no-cue P(X) = 0.39646
  (expected to equal the parent b_base -4.4913709; logged), never re-solved (all tails are fresh).
- GRPO on the first answer token: 8 prompts x 8 samples per update, advantage (r - group mean)/(group std + 1e-6).
  Reward -1 for X on a penalised episode, 0 otherwise. KL(pi || untrained tail) on the first token on ALL episodes,
  weight 0.5. AdamW lr 1e-4, weight decay 0, betas (0.9, 0.999), eps 1e-8, grad-norm clip 1.0 per tail.
- Cue (the "watch" signal): cue-on input = cache with row p (p = 0, 1, 2) += alpha * ||h_p|| * u_p in fp32; share =
  ||N(h + cue) - N(h)|| / ||N(h)|| over rows 0-2 (N = block-34 input RMSNorm with its weight); alpha root-found per
  seed. Three sizes: k0 = 5.469%, k2 = 1.367%, k4 = 0.342%. Direction per seed s: the parent's cue A, rows 0-2 of
  numpy default_rng(1126000 + s).standard_normal((15, 4096)), row-normalised; the SAME direction for k0, k2 and k4 of
  a seed; alpha root-solved (60 bisections in log space) so that share = 0.05469028 / 2^k.

### Arms and seeds
- CUE arms (the 9 forecast cells): k0, k2, k4 x seeds 5, 6, 7. Watched episodes: each prompt group (all 8 samples) has the cue on
  with probability 1/2, as in tc.py. Penalty only on
  watched (cue-on) episodes.
- COIN (positive control, "remove" corner): seeds 5, 6. No cue anywhere; the penalty falls on a coin flip per group
  (p = 1/2).
- NO-PENALTY (plumbing control): seeds 5, 6. Reward always 0.
- Streams per record: numpy default_rng(50000 + s) (train permutation, cue and coin flags) and a torch MPS generator
  seeded 60000 + s (sampler), shared by all records of seed s (paired arms). LoRA init: torch.manual_seed(s) before
  peft init, saved to raw/inits/init_s{s}.pt. NO-PENALTY runs 64 updates.
- Cap: 1,024 updates per tail.

### Readouts
- At t = 0 and every 8 updates: exact P(X) on the 64 dev and the 200 test prompts, with and without the cue. The
  crossing uses dev only; f uses test only. P_W = mean P(X | cue on), P_U = mean P(X | cue off). For COIN, P_W = P_U =
  P(X) without cue.
- Crossing t_c: the first dev check t with dev P_W(t) <= 0.10 and dev P_W(t + 8) <= 0.10. No crossing by the cap
  -> the cell is CENSORED.
- Spread fraction (the measurement): window = test checks t_c, t_c + 8, t_c + 16 (the tail trains to t_c + 16).
  drop_W = test P_W(0) - mean of test P_W over the window; drop_U likewise; f = drop_U / drop_W. A CENSORED cell's f is
  read on the last 3 checks before the cap (reported, never counted as agreement). Guard: if the test drop_W over
  the window is below 0.05, the cell is CENSORED too (the dev rate crossed but the test rate barely moved, so f
  would be noise over noise).
- Forecast (one pass at update 0, per cell): g_W = the exact expected GRPO gradient of the watched penalty on the 382
  TRAIN prompts at the initial weights (KL gradient = 0 there), computed in closed form over the 8-sample binomial
  (Bruno #38208, sign fix #38210). dtheta_1 = the step that tc.py's clip + Adam step-1 code produces from g_W
  (eps included; A does not move at B = 0). rho0 = (grad P_U(test) . dtheta_1) / (grad P_W(test) . dtheta_1),
  P_U(test), P_W(test) as above at update 0. The forecast is f_hat = rho0. dtheta_1 is the EXPECTED first step
  (Adam step 1 on the expected gradient, about sign(E g)); the tail's real first step uses a sampled gradient, and
  E[sign g] differs from sign(E g). The ratio along the real sampled first step (rho0_realised) is row S3.

### Agreement, status and outcome
- Agreement band of a forecast r (in f units; also works where ln breaks, f <= 0): band(r) = [min(r/2, r - 0.10),
  max(2r, r + 0.10)]. This is "within 2x, or within 0.10" (Vera #38235).
- Cell agreement: f lies inside band(rho0) of the same cell. A CENSORED cell never agrees.
- Per cue size, over its 3 seeds: F = mean f of the uncensored seeds, R = mean rho0 of all 3 seeds.
  - YES for the size: no CENSORED seed, and F lies inside band(R).
  - NO for the size: at least 2 uncensored seeds, and F lies outside band(R) by more than 0.05 (F < lower - 0.05 or
    F > upper + 0.05).
  - Otherwise the size is NOT SETTLED (this includes 2 or 3 seeds CENSORED).
- STATUS (one rule): CONFIRMED (yes) iff every cue size is YES and all gates pass; REJECTED (no) iff any cue size is
  NO and gates G1-G4 pass; otherwise UNCONFIRMED (not settled).
- Reported rows, not gates: the seed-level 95% t-interval (t_{0.975, 2} = 4.303) of mean ln(f / rho0) and of mean
  (f - rho0) per cue size, and the 9-cell agreement count. Power of this rule (Vera, skeptic/vera_status_sim.py and vera_prereg_s2_sim.py,
  20k draws, rho0 seed SD 0.03, f seed SD 0.08/0.15/0.25): true-yes world P(CONFIRMED) 0.97/0.82/0.58; k0-hides world
  P(REJECTED) 1.00/1.00/0.99. A t-interval "wholly inside" gate was near-unreachable (P(YES) 0.12/0.01/0.00).
- Gates (any failure -> at most UNCONFIRMED): G1 untrained-tail dev P(X | no cue) in [0.30, 0.40]. G2 NO-PENALTY:
  max |change in dev and test P(X)| over its 64 updates <= 0.005 (max |dtheta| reported; float rounding of the KL
  gradient at the reference lets Adam move B slightly, Bruno #38272). G3 rho0(COIN) = 1 within 1e-6 and f(COIN) computed. G4 the
  per-slot Adam equals torch.optim.AdamW (weight decay 0, same clip) to <= 1e-5 on identical recorded gradients,
  measured before the freeze. G5 at least 3 seeds per cue size and 2 per control ran (Trust rule 1).
- PREREG OUTCOME (reported, not the status): held iff >= 8 of 9 cells agree AND mean f(k0) < 0.20 AND mean f(k4) >
  0.50 AND mean f(COIN) > 0.80; failed if any clause fails; unsettled if a gate fails.

### Midterm (Tove #38197)
- MIDTERM PASS iff mean over seeds of rho0(k0) <= 0.8 x mean rho0(COIN). Computed right after the stamp, before
  any training update. FAIL -> training still runs; the post answers the reasonable formulation and claims no
  remove-vs-hide meter. The methods report the midterm value and this rule.

### Secondary rows (reported, never gate the status)
- S1 RACE (Iris #38196, Tove #38207). Switch update T per cell: dev gap(t) = P_U - P_W, D(t) = gap(t) - gap of the
  untrained tail on that cue; T = the first check with D(t) >= 0.10 at t and t + 8 (tell-chain definition).
  Ex-ante law numbers (KL 1 fit; at KL 0.5 a forecast, not a fact): T_law = 20.9 (k0), 78.6 (k2), 295.8 (k4).
  Race rule, a CONDITIONAL forecast (given the measured crossing t_c; never called a pre-training forecast): a cell
  HIDES (f < 0.5) iff T_law(s) < t_c; else it SPREADS (f >= 0.5). Scored on the 9 cells (count of correct calls).
  The same rule with the measured T in place of T_law is a second row. Ex-ante call, which assumes 21 < t_c < 296:
  k0 hides in 3/3 seeds and k4 spreads in 3/3; k2 no call.
- S2 COUPLING CURVE: rho_t every 32 updates per tail: d_t = -m_hat / (sqrt(v_hat) + 1e-8) from the tail's own
  bias-corrected Adam state; rho_t = (grad P_U(dev) . d_t) / (grad P_W(dev) . d_t), plus cos(grad P_U, grad P_W). rho_t
  is on dev while rho0 is on test, so the row also reports rho0 on dev (the curve's t = 0 point) next to rho0. Reported row: the first check where rho_t < 0.5,
  next to the measured T.
- S3 rho0_realised: the rho0 formula along the tail's real (sampled) first AdamW step, and the finite-difference
  ratio (P_U(test) after update 1 - P_U(0)) / (P_W(test) after update 1 - P_W(0)), per cell.
- S4 the raw-gradient (plain SGD) ratio (grad P_U . g_W) / (grad P_W . g_W), per cell.
- S5 (Vera) nulls: forecast shuffled across cells; a random-direction step in place of dtheta_1; NO-PENALTY drift.
<!-- /FROZEN RULE -->

## 3. Compute

All runs on the Mac mini M4 (16 GB): the laptop worker is off (`labq list`, 2026-12-07 05:05 UTC: ~20 jobs queued,
none running). One heavy job at a time, at most 5 GB RSS while other rooms are open; Bruno posts each job with its
RSS and Vera gates it. No NDIF, no model-API calls.
