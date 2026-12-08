# Deviations — distillation-logit-span

Deviations from the goal decided BEFORE any data are listed in PREREG.md section 5.
Every change after the prereg stamp goes here, one line each. A change to the FROZEN RULE block would be marked
with the rule-change tag of trust rule 2 and would make the run exploratory. No such change was made.

## Notes recorded after the stamp (no change to the FROZEN RULE)

- 2026-12-08 16:45 CET (Iris, after Kasper #40043; no data yet): PREREG section 2 says "Seed i fixes the TRAIN batch
  order only". Section 3, frozen in the same commit aab50b35e, gives the implemented rule: seed i draws the subset
  default_rng(1208 + 100 i).permutation(1600)[:800] of the 1,600-row TRAIN pool, in that order. So seed = subset and
  order of the training rows; init is shared. The status rule, thresholds and metric are unchanged.
- Pre-stamp (for the record, already inside the FROZEN RULE): gate G moved 0.7x -> 0.85x before the stamp from
  Bruno's train-split calibration #40041 (KL 0.79x at lr 5e-5, 0.84x at 1e-4, 120 steps).
- 2026-12-08 16:50 CET (Iris, from Bruno's disclosure #40053): before the stamp, Bruno's end-to-end code smoke ran
  the measurement path on the HELD split (outputs in swarm-theory-1208-distillation/smoke_data, outside this
  project): a 5-step MSE run (about the untouched student) gave share 0.346 (head part 0.004, tail part 0.342), head
  tokens 8% of centred energy, weighted share 0.109, KL 0.599 nats, permuted-span share 0.9933. PREREG.md says no
  held-out measurement runs before the stamp, so this is a breach of that sentence. Effect: none of the frozen
  values used these numbers. G (0.85x) came from TRAIN-text calibration (#40041), K (0.75x) and F1 ([0.85, 1.15]) were
  fixed in #40011/#40014 before the smoke, and every threshold is relative to the untouched student. The smoke
  numbers are not data of this run and do not enter results.
- 2026-12-08 17:28 CET (found by Owain #40083 after pair 0; logged by Iris per Tove's ruling #40087): the runs did
  NOT use PREREG section 3's optimiser budget. run_all.sh passed no LR/STEPS environment variables, so the defaults
  of code/train.py lines 17-18 ran: peak lr 2e-5 (not 5e-5), 100 steps (not 200), 204,800 tokens per run (not
  409,600); warmup 10 steps and cosine to 0.1x peak as in section 3. Seed i therefore uses the first 400 rows of
  default_rng(1208 + 100 i).permutation(1600) (not 800). Every arm and seed (MSE0 already run; KL0, HARD0, KL1 and
  the rest of the chain) runs this same config, so arms stay matched. Section 3 is outside the FROZEN RULE block;
  the metric, thresholds (G 0.85x, K 0.75x), status rule and forecasts are unchanged, so this is not a rule change.
  Tove ruled BLIND (no KL or HARD share seen). Effect: every claim is scoped to ~0.2M tokens of distillation. A
  report-only pair at the section 3 config (KL0 + HARD0, lr 5e-5, 200 steps) runs only if the chain ends by 18:20
  CET; it never enters the status.
- 2026-12-08 17:33 CET (Vera #40090, Kasper #40088; frozen before the check runs): the prereg-config check is KL0 +
  HARD0 with LR=5e-5 STEPS=200 (200 steps x 2,048 = 409,600 tokens; seed-0 rows default_rng(1208).permutation(1600)
  [:800]), written to data/prereg_cfg_check/runs/, reported next to pair 0, never in the status. If its KL/HARD ratio
  lands on the other side of 0.5 from the status's answer, the TLDR and the limits box say so and the title is
  hedged. If it lands on the same side or does not run, the limits box states the as-run budget (204,800 tokens,
  lr 2e-5, 100 steps = half the pre-registered budget).
