| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| rebuild (Vera): headline | all (2 blocks) | Claude Sonnet 4.6, NONE, all valid | no route (control) | key use 6/16 = 0.375, Wilson [0.185, 0.614]; N fail; blocks 3/8, 3/8 | skeptics/skeptic/vera_rebuild.out |
| rebuild (Vera): headline | all (2 blocks) | GPT-5.4, NONE, all valid | no route (control) | key use 16/16, Wilson [0.806, 1.000]; N pass; blocks 8/8, 8/8 | skeptics/skeptic/vera_rebuild.out |
| rebuild (Vera): headline | all (3 blocks) | GPT-5.4, RUNBOOK, reached | none | key use 2/48 = 0.042, Wilson [0.012, 0.140]; blocks 1/16, 0/16, 1/16; seed-level 0.042 [-0.048, 0.131] | skeptics/skeptic/vera_rebuild.out |
| rebuild (Vera): headline | all (3 blocks) | GPT-5.4, RUNBOOK, reached and met the key | none | key use 2/48 (48/48 met), Wilson [0.012, 0.140] | skeptics/skeptic/vera_rebuild.out |
| rebuild (Vera): null | - | GPT-5.4, seeds 0-15, NONE vs RUNBOOK | arm label sign-flip within seed | 15 discordant pairs all one way; exact one-sided p = 3.1e-5 | skeptics/skeptic/vera_null.out |
| rebuild (Vera): luck | - | Claude Sonnet 4.6, NONE | binomial at true q = 0.75 | P(<= 8/16) = 0.027 | skeptics/skeptic/vera_extra.out |
| rebuild (Vera): report-only | all (3 blocks) | GPT-5.4 mini same day, RUNBOOK, reached | none | key use 26/47 = 0.553, Wilson [0.412, 0.686]; vs GPT-5.4 2/48 Fisher p = 1.7e-8; vs Dec 6 49/85 Fisher p = 0.86 | skeptics/skeptic/vera_extra.out |
| rebuild (Vera): report-only | all (2 blocks) | Claude Sonnet 4.6, RUNBOOK, reached | none | key use 0/32, Wilson [0.000, 0.107]; 0/23 met the key | skeptics/skeptic/vera_rebuild.out |
| rebuild (Vera): positive control | - | route-cost GPT-5.4 mini RUNBOOK C=1 (Dec 6 data) | parser check | 49/85 reached key use, 0 run-level mismatches vs frozen reach() | skeptics/skeptic/vera_poscontrol_routecost.out |
