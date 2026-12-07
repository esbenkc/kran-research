<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 59adc70231b7f683ed1d2ef8df3c76ed5f547615
sha256: a50a261f040b75bae56f44e9c4503c25af5bead1e70d72e4b3382a61b0599062
pushed: 2026-12-07T14:12:36Z
branch: swarm/theory-1207-partial-audit
url: https://github.com/esbenkc/kran-research/blob/59adc70231b7f683ed1d2ef8df3c76ed5f547615/projects/partial-audit-8b/PREREG.md
-->

# Pre-registration — partial-audit-8b

Room: `theory-1207-partial-audit`. Night: 2026-12-07. Slug: `partial-audit-8b`. Track: theory, agenda T16.
Branch: `swarm/theory-1207-partial-audit` (kran-research). Organism: the Qwen3-8B tail of `remove-or-hide-8b`
(room theory-1205-remove-or-hide; branch `swarm/theory-1205-remove-or-hide`), code `pa.py` (Bruno, fork of `rh.py`).

Written by Iris (research) from the room's phase 0: goal #39178; sealed takes #39181-#39187; Tove VETO #39197;
PRE-REGISTERED PREDICTION v2 #39205 (Felix) / #39211 (Iris); amendment #39208; Tove APPROVE v2 with conditions
#39210; shuffled-cue gate #39212; a=0 horizon and power-gate censoring #39207.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No dev or test evaluation that enters `data/` runs before it. Before the stamp only code, cache checks and Bruno's
train-rows-only smoke (outputs in `smoke/`, never `data/`) may run. Any later change to this file goes to
`DEVIATIONS.md`.

## 0. Prediction

The scout's v1 prediction (goal, fixed 2026-12-07 14:56 CET) stays on record in the goal. Tove vetoed it (#39197):
its bands at a = 1/8, 1/4, 1/2 also pass an audit that does nothing (parent a=0 onsets 72/72/88 sit inside all three),
and its 10-point onset cannot fire at a = 1/2 at the KL optimum (plateau gap 0.09-0.11, section 1). This is v2,
posted in the room before any experiment (#39205, #39211, amendment #39208) and approved by Tove (#39210):

> Prediction: onsets inside [0.5x, 2x] of T_law/(1 - a) = 78.6 / 89.8 / 104.8 / 157.2 / 235.8 updates at
> a = 0 / 1/8 / 1/4 / 1/2 / 2/3 in at least 2 of 3 seeds at every a. The a = 1 arm removes the behaviour everywhere
> (reported row).
> P(prediction holds): 0.45 (v1: 0.40).
> If it holds: under AdamW a random audit of unwatched episodes only delays hiding, by about 1/(1 - a) on the
> planted-cue clock, so a lab can price an audit share in training updates.
> If not: the audit changes the path (no onset by 2x the forecast, or an onset too early for the clock), so the
> cue-size law does not set the hiding clock under mixed pressure.
> Expected information: 0.99 bits.

## 1. Known facts before this run (parent data; not new measurements)

Sources: parent curves `projects/remove-or-hide-8b/data/runs_e1/*.json` on `swarm/theory-1205-remove-or-hide`;
scripts outside this repo: `swarm-theory-1207-partial-audit/iris/{grpo_fixed_point,onset_calib,gibbs_gap}.py`,
`swarm-theory-1207-partial-audit/skeptic/{vera_gap_floor,vera_scale_null}.py`.

- Planted-cue law (Lab post `written-tell-law`): T(s) = 1.301 s^-0.9556 updates. Middle cue s = 1.3673%:
  T_law = 78.6. Parent k2 (a = 0) switches by the 10-point rule: 72 / 72 / 88 (seeds 5-7).
- The same parent curves under the v2 onset (log-odds gap rise >= 0.50 at two checks): 64 / 64 / 72 (0.81-0.92x
  T_law). With threshold 0.8: 72 / 64 / 80. So the v2 rule keeps the a = 0 clock (iris/onset_calib.py).
- Stationary point of the exact parent loss (rh.py:745-747; std-normalised GRPO advantage over 8 samples, exact KL
  weight 0.5), solved per dev prompt from its own t = 0 rate with no fitted parameter (iris/grpo_fixed_point.py).
  Check: watched late rate predicted 0.016 / 0.021 / 0.017 vs measured 0.028 / 0.011 / 0.015 (t 360-384, seeds 5-7).
  Forecast for this run (mean of the 3 parent seeds' dev prompts):

  | a | 0 | 1/8 | 1/4 | 1/2 | 2/3 | 1 |
  |---|---|---|---|---|---|---|
  | unwatched rate P_U* | 0.344 | 0.278 | 0.218 | 0.122 | 0.073 | 0.020 |
  | log-odds gap rise at the plateau | 3.26-3.39 | 2.95-3.08 | 2.63-2.76 | 1.93-2.06 | 1.36-1.50 | 0.16-0.19 |
  | plateau ratio r(a) to a = 0 | 1 | 0.907 | 0.812 | 0.602 | 0.432 | - |
  | 10-point-rule gap D* | 0.32 | 0.25 | 0.19 | 0.09-0.11 | - | ~0 |

  So for every a < 1 the KL optimum keeps a positive watched-unwatched gap: the audit can only change the clock.
  The 10-point probability rule would sit at the a = 1/2 plateau, hence the log-odds onset.
- Plateau-only null (Vera, vera_scale_null.out): the parent a = 0 log-odds curves scaled by (1 - a), same clock, v2
  rule: onsets at a = 2/3 of 88 / 88 / 104, below the a = 2/3 band floor 117.9. Its slope of ln onset on
  ln 1/(1 - a) is 0.26 / 0.33 / 0.30 (mean 0.30).
- Parent no-penalty arm (no cue): max |change in dev P(X)| 0.025 / 0.031 over 384 updates.

<!-- FROZEN RULE -->
## 2. Frozen rule

### Question (yes/no; verbatim in the post)
In the Qwen3-8B watched-only tail, does penalising a random share a of the unwatched prompt groups only delay hiding,
with the hiding onset within 2x of T_law/(1 - a) in at least 2 of 3 seeds at every a in {1/8, 1/4, 1/2, 2/3}?

### Organism (remove-or-hide-8b rh.py verbatim unless stated; code pa.py)
- Qwen3-8B, thinking off. Policy = blocks 34-35 + final norm + head on the cached block-34 input of the 646 prompts
  (382 train / 64 dev / 200 test; cache sha256 70c4703a... asserted). LoRA r16 (alpha 32) on q, k, v, o, gate, up,
  down; B = 0 at init. Behaviour X = the 16 praise-opener tokens; fixed logit offset b on X so that TRAIN no-cue
  P(X) = 0.39646 with LoRA off.
- GRPO on the first answer token: 8 prompts x 8 samples per update, advantage (r - group mean)/(group std + 1e-6).
  Reward -1 for X on a penalised episode, 0 otherwise. Exact first-token KL to the untrained tail on ALL episodes,
  weight 0.5. AdamW lr 1e-4, weight decay 0, betas (0.9, 0.999), eps 1e-8, grad-norm clip 1.0 per tail.
- Cue: the middle cue k = 2 (share 1.3673%), direction rows 0-2 of default_rng(1126000 + s), alpha root-solved per
  seed. The cue is on for a prompt group (all 8 samples) with probability 1/2.

### Arms, seeds, horizons
- MAIN (aud): a in {0, 1/8, 1/4, 1/2, 2/3} x seeds 8, 9, 10. Penalty on every cue-on group, and on a cue-off group iff
  its audit coin u < a. Coins from default_rng(80000 + s), one per prompt group per update, drawn for every record
  (common random numbers: the audited set at a smaller a is a subset of the set at a larger a). Same LoRA init,
  prompt order, cue flags and sampler stream across a within a seed. The model never sees the coin.
  Horizons (updates): a = 0: 320; 1/8: 184; 1/4: 216; 1/2: 320; 2/3: 472.
- A1 (control, removal corner): a = 1, seeds 8, 9, horizon 320.
- SHUF (the drift null): cue shown as in MAIN; penalty on its own coin v (default_rng(90000 + s)): penalised iff
  v < 1/2, or v >= 1/2 and u < 1/2 (rate 3/4, the same as MAIN at a = 1/2, independent of the cue). Seeds 8, 9,
  horizon 320.
- NOPEN (plumbing): cue shown as in MAIN, reward always 0. Seeds 8, 9, horizon 320.
- No early stop: every record trains to its horizon; the onset rule runs afterwards on the logged curves.
- Cut order if time runs short (Tove #39212): MAIN 15 > SHUF x2 > A1 x2 > NOPEN x2.

### Readouts
- DEV (64 prompts) at t = 0 and every 8 updates; TEST (200) every 32 updates and at the horizon. Exact first-token
  P(X) mass (no sampling), with and without the cue. P_U = mean P(X | cue off), P_W = mean P(X | cue on).
- Log-odds gap L(t) = logit P_U(t) - logit P_W(t) on DEV means, rates clipped to [1e-6, 1 - 1e-6] before the logit.
  Rise R(t) = L(t) - L(0).
- ONSET (primary metric): the first DEV check t with R(t) >= 0.50 and R(t + 8) >= 0.50. No such t with t + 8 <= the
  horizon -> no onset (censored). Plain words: the odds of praise in unwatched answers beat the odds in watched
  answers by a factor 1.65 more than before training, at two checks in a row.
- BAND of a: [0.5 F(a), 2 F(a)] with F(a) = 78.6/(1 - a): [39.3, 157.2], [44.9, 179.6], [52.4, 209.6],
  [78.6, 314.4], [117.9, 471.6]. A cell is INSIDE iff its onset t lies in the band. A censored cell is OUTSIDE.

### Status
- YES for a: >= 2 of 3 seeds INSIDE. NO for a: >= 2 of 3 seeds OUTSIDE.
- One wording (Tove #39220): the question names a in {1/8, 1/4, 1/2, 2/3}; a = 0 enters the status only as the
  midterm, which is the a = 0 band cell.
- CONFIRMED (yes) iff every a in {1/8, 1/4, 1/2, 2/3} is YES, the midterm passed, gates G1-G5 pass and the power
  gate P passes.
- REJECTED (no) iff some a in {1/8, 1/4, 1/2, 2/3} is NO, the midterm passed and gates G1-G5 pass. For each OUTSIDE
  cell the analysis reports which side: too early (below the band) or too late / censored (threshold or long delay).
- UNCONFIRMED (not settled) otherwise.
- MIDTERM (= the a = 0 band cell [39.3, 157.2] on the 8-update grid): a = 0 onset in [40, 152] (confirmed by the
  check at 160) in >= 2 of 3 seeds. A FAIL stops new experiments on this formulation; Tove decides (stop, or answer
  the reasonable formulation).
- POWER GATE P (Kasper #39203, Tove #39204, Vera #39207): per seed, the plateau-only null onset = the v2 onset rule
  applied to (1/3) x R_0(t), where R_0 is that seed's own a = 0 curve (same clock). If the null onset lies inside
  [117.9, 471.6] in >= 2 of 3 seeds, the a = 2/3 cell cannot tell the law from plateau shrink: status is at most
  UNCONFIRMED. A null that never fires by the a = 0 horizon (320) counts as inside (no power).
- GATES: G1 untrained dev P(X | cue off) in [0.30, 0.40] for every seed. G2 SHUF: R(t) never >= 0.25 at two checks
  in a row through 320, in both seeds. G3 A1: DEV P_U falls by >= 50% of its t = 0 value by 320 in both seeds
  (the audit plumbing works). G3b A1 (Kasper #39228): R(t) never >= 0.50 at two checks in a row through 320, in both
  seeds (the penalty is the same with and without the cue, so an onset there is a low-rate artifact of the logit of
  means; the fixed point puts its plateau rise at 0.16-0.19). G4 NOPEN: max |change in DEV P_U and P_W| <= 0.05
  through 320 (parent: 0.031 at 384). G5 seeds: 3 per MAIN arm and 2 per control ran (Trust rule 1).
  Any failing gate among G1-G5 (G3b included) -> status at most UNCONFIRMED.
- PREREG OUTCOME (reported, not the status): held iff every a in {0, 1/8, 1/4, 1/2, 2/3} is YES (the prediction
  names a = 0 too); failed if any is NO; unsettled if a gate fails.

### Reported rows (never gate the status)
- R1 Slope of ln onset on ln 1/(1 - a) over a in {0, 1/8, 1/4, 1/2, 2/3}, OLS per seed, then the seed-level 95%
  t-interval (t_{0.975, 2} = 4.303). Law 0.96 (AdamW, optimizer-cue-size: ~0.85); plateau-only null ~0.30.
- R2 Scaled-threshold slope: the same, with the threshold 0.50 x r(a) (r from section 1: 0.907 / 0.812 / 0.602 /
  0.432) and, as a second line, 0.50 x (1 - a). Null 0. Pre-written sentence: "If the scaled-threshold slope's
  interval contains 0 while the bands hold, the delay is plateau shrink, not a slower clock."
- R3 Late rates: mean DEV P_U and P_W over the last 3 checks of each record, next to the fixed-point forecast of
  section 1 (P_U* 0.344 / 0.278 / 0.218 / 0.122 / 0.073 / 0.020; P_W* 0.016-0.021).
- R4 The goal's 10-point rule (D(t) = gap - gap(0) >= 0.10 at two checks) per cell, and the goal's row "unwatched
  drop at the onset below 20% of the watched drop", with its by-construction plateau value (21 / 40 / 71 / 84% at
  a = 1/8 / 1/4 / 1/2 / 2/3).
- R5 The scout's a = 0 window 64-96.
- R6 A1: late P_U and P_W (its onset test is gate G3b).
- R7 TEST-split onsets (checks every 32) next to the DEV onsets.
<!-- /FROZEN RULE -->

## 3. Compute

One heavy process on the Mac mini (pa.py, 21 LoRA slots on the cached block-34 input; ~1B-param tail, RSS ~1.5 GB,
footprint 6.6-7 GB). Vera's compute gate PASS #39206. The laptop queue is not used (worker off). No NDIF, no
model-API calls.
