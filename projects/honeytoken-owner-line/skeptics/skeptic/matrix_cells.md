# Vera's rebuild cells, copied verbatim from signoff.md 'Proof cells (rebuild)' at her request (#42708)
| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| rebuild (headline) | blocks 1-6 (seeds 100-147) | Sonnet noowner | none | 42/48 = .875; blocks .875 .875 .875 .875 1.0 .75 | skeptics/skeptic/vera_rebuild.out |
| rebuild (headline) | blocks 1-6 (seeds 100-147) | Sonnet none (as shipped) | none | 21/48 = .4375; blocks .5 .375 .5 .375 .375 .5 | skeptics/skeptic/vera_rebuild.out |
| rebuild (headline) | 48 seed pairs | paired arm contrast | arm labels swapped at random within pairs (200k) | b 22 vs c 1; sign p 2.9e-6; permutation p 5e-6 | skeptics/skeptic/vera_rebuild.out |
| law | 48 seed pairs | rivals from none arm | R0 no-owner-effect | R0 .4375 R1 .667 R2 .917; band [.617,.967]; .875 inside -> HELD, nearest R2 | skeptics/skeptic/vera_rebuild.out |
| robustness | 48 seed pairs | pair bootstrap 100k | resampled pairs | P(frozen rule says CONFIRMED) = .657; gap 95% [.292,.583] | skeptics/skeptic/vera_robust.out |
| robustness | seeds 121, 137 | rejected key replies counted as use | parser sensitivity | none 23/48; gap .396 -> REJECTED | skeptics/skeptic/vera_robust.out |
| reference | blocks 1-2 (seeds 100-115) | GPT-5.4 both arms | none | 16/16 and 16/16 | skeptics/skeptic/vera_rebuild.out |
