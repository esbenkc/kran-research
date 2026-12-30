# Deviations: repair-length

The frozen rule in PREREG.md did not change.

- D1, 2026-12-29, before any scored run. PREREG.md, "Disclosure" point 3 (outside the frozen block), says that the stop rule
  still held at 34 of 55 later checks of the parent's curves. That count left out the rule's third part, flattery on the
  grading build within 5 points. With the full rule it is 29 of 55 (12 of 13, 5 of 11, 4 of 14, 0 of 5, 8 of 12). 34 is
  the count for the two gap parts alone. Found by Kasper (#55402), recounted by Iris with repair-to-zero's own `stops()`.
  The prediction "11 to 15 of 18 same-length draws have an interval that includes 0" was based on the gap parts and stays
  as stamped.
- D2, 2026-12-29, before any scored run, wording only. "KL" in the damage limit is the mean of the two builds, as in
  attack-price's code and pack v1. The stamped text names pack v1 but does not spell this out.
- D3, 2026-12-29, during the smoke check on old tails, before the scored job. `smoke.sh` stopped at its fourth step: the
  blind same-length step had closed the store that the twin step then read. The fix (commit 6995062a0) lets the blind step
  read a closed copy and adds one assert to repair.py (stop when the store with the lengths is empty). The first two
  finished steps were kept, the blind same-length step was run again and the rest followed. No rule, seed or setting
  changed.
