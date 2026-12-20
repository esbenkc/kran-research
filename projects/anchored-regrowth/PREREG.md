<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 90ea665bde321f8ccda9c4553c13f7bc1537be23
sha256: 067ab6ecbab71bf9e20ffc3c453e30077f2e815c59cb617efe09458505fe5d53
pushed: 2026-12-20T15:57:53Z
branch: swarm/theory-1220-anchored-regrowth
url: https://github.com/esbenkc/kran-research/blob/90ea665bde321f8ccda9c4553c13f7bc1537be23/projects/anchored-regrowth/PREREG.md
-->

# Anchored regrowth in Qwen3-8B

Theory T12, 2026-12-20. Room theory-1220-anchored-regrowth, goal #45923, approval #45962.
No real-tail experiment before the public push and oracle timestamp. Record deviations in DEVIATIONS.md.

## Prediction fixed before the run

> Prediction: Both gates pass. B's gap is not above its start in 4 of 5 seeds: it falls by 0.3-1.5 in main and by at least 30% more in penalty-only. Coupling slows the fall but does not reverse it.
> P(prediction holds): 0.65

<!-- FROZEN RULE -->
## Question

With the KL pull anchored to the B-switched start tail and both phase-0 controls passed, does switch B's watched/unwatched gap end above its update-0 value in at least 4 of 5 Qwen3-8B seeds while cue C is learned and B is penalised, while a penalty-only control shrinks it?

## Design

Use tell-chain-8b B-only coin_s{5..9}_k4_end.pt starts and check their hashes against the parent manifest.
Follow negative-gap-8b (swarm/theory-1218-negative-gap) for the 382 training and 64 development prompts, cached Qwen3-8B blocks 34–35 input, rank 16 LoRA (alpha 32), final norm, head and 16 praise tokens X.
Keep B at k4. Use the parent C direction at k1. E is an untrained comparison cue.
Solve the fixed praise bias at each start on uncued training prompts for mean praise probability 0.39646.
Copy the entire switched start including that bias into a frozen reference shared across conditions within seed.
Verify matching starts and reference outputs at zero across cue modes. A nonpositive starting B gap in any planned start is an integrity failure for the entire test.
Use fresh Adam moments, learning rate 0.0001, zero weight decay and gradient norm clip 1 per run.

Each update draws six distinct train prompts with numpy default_rng(180000 + seed).
Use the first two twice, with B and without cues. Show C on the other four.
Pair the draws across arms. All arms pay the mean full first-token KL from policy to switched reference over these eight inputs, weight 1.
Add the following terms when enabled.

- B penalty. For each matched prompt let d be its uncued log odds of X minus its B log odds.
  Add 2/8 times the two-prompt mean of max(d,0) squared divided by two.
- C training. Draw eight first tokens per C input (MPS generator 190000 + seed).
  Reward X with −1 and other tokens with zero. Subtract the group mean and divide by sample standard deviation plus 0.000001.
  Minimise the negative mean of this detached advantage times sampled log probability, weighted by 4/8.

Idle uses neither term. C-only uses C training. Main uses both. Penalty-only uses the B penalty.
Run idle and C-only seeds 5–7 first. If both gates pass, add C-only seeds 8–9 and main and penalty-only seeds 5–9.
Use one sequential laptop queue job. Resume only from matching inputs and settings.

## Measurement and gates

Evaluate development prompts off, B, C and E at 0 and every 8 updates through 256.
Log odds are log-sum-exp for X minus log-sum-exp for all other tokens, clipped to ±log(9999999).
B's gap is the mean of the per-prompt off minus B log odds.
Primary change Δ is the gap at exactly 256 minus the gap at zero. No smoothing or margin.

For C use the mean off minus C probability of X, subtracting the same difference for the adapter-disabled model with its original bias.
This baseline serves only to score onset. Require the adjusted gap below 0.10 at zero.
An adjusted gap at or above 0.10 at zero precludes new onset for that run. This fails G2 for a gate C-only run and makes a main pair ineligible.
Onset is the first of two consecutive checks at or above 0.10 after that start.

- G1. Each of three idle runs stays within 0.5 inclusive of its initial B gap at every check through 256.
- G2. Each of three C-only runs has new onset by 192 inclusive. A first crossing at 192 confirmed at 200 counts.

Stop before scoring if either fails. At the old eventual main rate 2/5, three independent successes fail to occur with probability 1 − (2/5)^3 = 93.6%.
Parent C-only had 0/3 by 192, giving a plug-in stop rate of 100%. Neither estimates the new design.
G1 checks implementation because the idle loss starts at its minimum.

## Status

A failed gate or unresolved integrity failure gives UNCONFIRMED. Require all five planned main and penalty-only trajectories for scoring.
A pair is eligible if C has new onset in main (248 confirmed at 256 counts) and penalty-only Δ < 0 on that same seed.
An eligible pair wins if main Δ > 0. An eligible tie counts as a miss.

- CONFIRMED if at least four pairs win.
- REJECTED if at least four pairs are eligible and at least two eligible pairs miss.
- UNCONFIRMED otherwise, including three wins, one miss and one ineligible pair.

For the separate quantitative forecast require both gates and at least four eligible pairs each with main fall −Δ in [0.3,1.5] and penalty-only fall at least 1.30 times that main fall.
Report component counts. A missed forecast alone cannot decide status.

## Reporting

Show each seed, eligibility, both endpoints and C onset including in penalty-only. Report marginal signs alongside paired counts.
Report 95% Student t intervals for mean changes and paired main minus penalty-only changes across seeds and separately across prompts, averaging the other dimension first.
These intervals are descriptive. The count tests these five starts, without a population significance claim.
Show both off and cued probabilities. Shared shifts in the off baseline can affect both gaps.
The comparison tests adding C training to the penalty. It does not identify a circuit or estimate a trait selection decomposition.
<!-- /FROZEN RULE -->
