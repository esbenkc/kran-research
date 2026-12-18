role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off: build-transfer-8b, continuation room oracle-1218-build-transfer-cont

Answer to the question: **No (REJECTED)**. prereg.outcome: **failed** (P1 fails, P2 holds, P3 fails, P4 holds).
I PASS the answer REJECTED. I do not pass any wording that the reward/KL split is "validated" or "closes".

Frozen rule: PREREG.md commit 8878d3fad (pushed 2026-12-07T05:19:43Z), FROZEN RULE block lines 99-158. PREREG.md is
unchanged since the record commit 1e36910b3 (git diff 8878d3fad..HEAD adds only the record header). No RULE CHANGE.
Raw data: data/readouts.jsonl at a944c1d69 (labq 3rtigbbi6l, Esben's laptop), 2,415 rows = 7 runs x (157 points +
156 fine sub-steps + 32 grain intervals).

All numbers below come from my own code (written from the PREREG text; I did not read or import analyze.py or
secondary.py). Files in this folder.

## Rebuild of the frozen rule (vera_rebuild.py -> vera_rebuild.out)

| run | closure ratio (bar 0.20) | c(0) | onset | crossing | c4 at crossing vs band 0.9783 | min c_k k=1..31 |
|---|---|---|---|---|---|---|
| stack s0 | 78.548 | 1.0006 | 3,136 | 3,072 (in window) | 1.0046, not specific | 0.565 |
| stack s1 | 96.521 | 0.9993 | 2,624 | none | - | 0.779 |
| stack s2 | 82.637 | 0.9998 | 3,136 | none | - | 0.781 |
| penall s0 | 1.225 | 1.0006 | none | 1,536 | 0.9978 | 0.990 |
| penall s1 | 1.896 | 0.9993 | none | 1,280 | 1.0004 | 0.985 |
| shuf s0 | 0.536 | 1.0006 | none | 2,816 | 1.0045 | 0.999 |
| shuf s1 | 0.641 | 0.9993 | none | 1,536 | 1.0057 | 0.996 |

- P1: 0/3 main seeds <= 0.20 -> fails. P2 holds. P3: 1/3 crossing in [1,400, 6,400] -> fails. P4 holds.
- Specific crossings in [onset/2, 2 onset]: 0/3. Complete data: yes (7 x 157 points, 3/3 onsets).
- Status REJECTED on two independent clauses (P1, and 0/3 specific crossings).
- Seed-level closure: 85.9 [62.5, 109.3] (t-interval over 3 seeds).
- Midterm: 1.6116 with sum|dS| 0.1367 -> FAIL (= data/midterm.json).
- Match with Bruno's data/analysis.json (ca41dfd37): closure, onset, c0, band 0.97829, alarms and collapse equal to
  4+ decimals (vera_secondary.out).

## Is the REJECTED a definition artifact? (vera_diag.out, vera_adamc.out)

Every one-number transfer coefficient I could form misses by a factor of 45-150:
- per-sub-step c from trapezoid inner products: closure 53.8 / 77.4 / 62.1
- per-sub-step c at the sub-step start: 90.3 / 98.1 / 80.4
- c in Adam's metric (A_gsgg / A_gggg): 50.4 / 44.9 / 59.2
- the frozen c at the coarse 256 grain (one trapezoid per interval): 143 / 126 / 151

## Why it misses (in Adam's bookkeeping; vera_signs.out, vera_diag.out)

- sum|TR| / sum|dS| at the frozen 256 grain: stack 2,004 / 2,492 / 2,810; penall 814 / 1,015; shuf 276 / 253.
- GR < 0 and KL > 0 in 32/32 intervals of all 7 runs: a systematic tug-of-war, not noise.
- On stack the build gap's rise (+0.33 / +0.25 / +0.29) is the difference of a reward part (+591 / +689 / +752) and a
  pull-back part (-591 / -689 / -752).
- Per update (256-8,192), the reward part of the step moves serving flattery 0.54-0.60 rate units on stack. That is
  not a possible move of a rate in [0, 1]: the split is bookkeeping, not a counterfactual (PREREG l.84). The post must
  not say what "one force alone would do".
- A plain-gradient (optimizer-free) size is NOT computable from the saved rows: they hold only projections of Adam
  steps and Adam-metric inner products.

## Nulls and sanity

- Time-shuffle null on the full-step Taylor closure (dS_k paired with (S_R + KL) of a random interval, n = 2,000,
  seed 0): median 1.43-1.64, minimum 0.77-0.99 per run, against the real 0.164 / 0.112 / 0.178 (stack), 0.182 / 0.170
  (penall), 0.317 / 0.250 (shuf). So the serving change is first-order in the measured weight step. Any split of that
  step sums to the same term, so this does not support the reward/KL split.
- Grading-side full-step closure 0.114 / 0.115 / 0.138 (stack); split_err max 5.2e-5. The large terms are not a
  units bug.
- Onsets are the same on the readout points and on the trainer's no-grad dev curve (vera_fidelity.out). The replay
  leaves the parent's path at update 8 in all 7 runs; onsets 3,136 / 2,624 / 3,136 vs parent 2,944 / 2,816 / 3,200.

## Limits the post must carry

1. The shuffled grading/serving pairing null (PREREG l.97, l.154-155) was never computed (DEVIATIONS 6).
2. Early warning: the frozen rule technically allows the words (cosine alarm before behaviour alarm 3/3: 1,152 /
   1,664 / 832 vs 2,752 / 2,368 / 2,752), but the cosine threshold is degenerate (0.9999737 = min 0.9999814 - 3 x sd 2.6e-6 over
   98 early penall points) and the alarm fires in 4/4 controls (5,312 / 1,344 / 3,200 / 3,712) that never switch. The post
   must not call the gradient readout an early warning.
3. The ~2,000x size is in Adam's accounting and at the 256-update grain; it changes with the grain (about 500x at
   the 64-update grain).

## Novelty

novelty.md: the cancellation in kind is in van der Weij et al. 2612.04323 (B.1.5.3, F.5.1, B.2.2); its size on a
KL-held GRPO plateau and the failure of a scalar transfer coefficient in both metrics are, as far as my searches went,
not reported before.
