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

## Report-only additions after the stamp (never in the status)

1. `report_only.gamma_from_ranked_base` (Kasper #42487, asked BEFORE the fetch): gamma calibrated with the ranked run
   of `base` (3a5fdf6e) as the NVL point; B_u per scenario and the base2 held-out error on that host.
2. `report_only.frontier_clock_adjusted` (added AFTER I saw the midterm fail, post hoc): the frontier's clock scaled by
   the clock ratio of `base` on the two NVL hosts (campaign dev board 1,307.0 MHz vs ranked host 1,371.3 MHz at the same
   1,199 TOPS), then B_u per scenario. It explains the failure; it does not enter the status.
3. `fetch.py`: the tpow clone moved from data/_tpow to data/raw/_tpow (gitignored). No change to any fetched value.
