# Deviations — tpow-gap

## v2 re-freeze before any fetch (2026-12-17 ~22:45 PST, Bruno)

Not a RULE CHANGE after data: no fetch.py or analysis.py run on real data happened before v2. Version 1 (commit
516f744a1) was pushed but never stamped by `oracle.py prereg` (GitHub's activity API had not shown the push yet).

What changed inside the FROZEN RULE block, and why:
1. Status direction and bar. v1: CONFIRMED if B_u < R_public / 0.85 in every scenario. Kasper (#42479) showed that with
   e fixed, B_u <= R_front / u_front = 1,511, so v1 passed by algebra, and that "< 15 %" is the non-robust direction
   (a private kernel can also cut e). v2: CONFIRMED if B_u >= R_public / 0.90 in every scenario (more than 10 %
   headroom); REJECTED if B_u < R_public / 0.90 in every scenario.
2. Midterm target and nulls. v1 predicted the NVL clock with no null. v2 predicts NVL TOPS from NVL power and clock and
   must beat two nulls (gamma = 0 power scaling; the base binary's board ratio), as Kasper asked (#42467).

Information available when v2 was written (disclosed in PREREG.md): Iris's and Kasper's room posts with values from
the ranked table (#42471-#42479), and my own hand estimate of gamma from the campaign `base` pair (0.8-1.2).
