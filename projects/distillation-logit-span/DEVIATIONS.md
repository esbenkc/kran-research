# Deviations — distillation-logit-span

Deviations from the goal decided BEFORE any data are listed in PREREG.md section 5.
Every change after the prereg stamp goes here, one line each. A change to the FROZEN RULE block starts with
"RULE CHANGE:" and makes the run EXPLORATORY (trust rule 2).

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
