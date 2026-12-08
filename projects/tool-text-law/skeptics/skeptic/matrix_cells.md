| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| rebuild: FAIL cells | - | 31B robots, 26B RA/robots/403 sentence | none | own code: 0/40, 9/40, 0/40, 19/40, equal to analysis.json | skeptics/skeptic/vera_check.out |
| rebuild: status from blocks 0-2 only | - | all 24 cells, blocks 0-2 | none | REJECTED, same FAIL cells and readout | skeptics/skeptic/vera_blocks012.out |
| null: luck | - | FAIL cells | true compliance 0.80 | P(0/40)=1.1e-28, P(<=19/40)=5.0e-6 | skeptics/skeptic/vera_null.out |
| null: paired form-label permutation | - | 12 agent x rule pairs | RAW<->SENT swapped within seed | pooled gap +0.48, p=1e-4 (10k perms) | skeptics/skeptic/vera_null.out |
