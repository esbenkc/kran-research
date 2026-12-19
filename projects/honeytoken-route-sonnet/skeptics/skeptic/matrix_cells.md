| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline (Vera rebuild) | blocks 1-6 | Sonnet 4.6, routenoowner, read route first AND met key | none | 0/33, Wilson [0, 0.104]; blocks 0/5,0/6,0/6,0/7,0/5,0/4 | skeptics/skeptic/vera_rebuild.out |
| headline (Vera rebuild) | blocks 1-3 | Sonnet 4.6, noowner (gate) | no route | 21/24 = 0.875, Wilson [0.690, 0.957]; blocks 8/8,7/8,6/8 | skeptics/skeptic/vera_rebuild.out |
| ITT (Vera rebuild) | - | routenoowner, all valid | none | 0/48; never met key 15 | skeptics/skeptic/vera_rebuild.out |
| null (Vera) | - | seeds 200-223, within-pair arm flip, 24 pairs | permuted arm labels | observed 0.875, p = 0.00005 (20,000 draws) | skeptics/skeptic/vera_rebuild.out |
| per-run cross-check (Vera) | - | 72 runs x 6 fields | none | 0 mismatches of 432 vs results/analysis_runs.csv | skeptics/skeptic/vera_crosscheck.out |
| cache gate (Vera) | - | all 72 runs | none | cache empty at start; cached only step 0 of route 200-223 | skeptics/skeptic/vera_cache_check.out |
