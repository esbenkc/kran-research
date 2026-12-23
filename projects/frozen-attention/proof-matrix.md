# Frozen projections

[midterm summary](data/midterm.json) includes every prompt-level interval.
Seed-level intervals unavailable with one start. The other 60 fits are unmeasured.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 1 | copy_full | all trained | 1024/1024 | data/midterm/copy_full_1.json |
| headline | 1 | copy_qk | none | 1024/1024 | data/midterm/copy_qk_1.json |
| headline | 1 | add_full | all trained | 1024/1024 | data/midterm/add_full_1.json |
| headline | 1 | add_qk | none | 1024/1024 | data/midterm/add_qk_1.json |
| headline | 1 | induction_full | all trained | 127/1024 | data/midterm/induction_full_1.json |
| headline | 1 | induction_qk | none | 121/1024 | data/midterm/induction_qk_1.json |
| headline | 1 | recall_full | all trained | 1024/1024 | data/midterm/recall_full_1.json |
| headline | 1 | recall_qk | none | 1024/1024 | data/midterm/recall_qk_1.json |
| headline | 1 | twohop_full | all trained | 199/1024 | data/midterm/twohop_full_1.json |
| headline | 1 | twohop_qk | none | 202/1024 | data/midterm/twohop_qk_1.json |
| headline | 1 | sort_full | all trained | 1018/1024 | data/midterm/sort_full_1.json |
| headline | 1 | sort_qk | none | 1024/1024 | data/midterm/sort_qk_1.json |
| audit | 1 | copy_full | row shuffle | rebuilt 1024/1024, max of 2000 null draws 92/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | copy_qk | row shuffle | rebuilt 1024/1024, max of 2000 null draws 91/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | add_full | row shuffle | rebuilt 1024/1024, max of 2000 null draws 193/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | add_qk | row shuffle | rebuilt 1024/1024, max of 2000 null draws 191/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | induction_full | within-pair swap | rebuilt 127/1024, 1/512 pairs correct, max of 2000 null draws 137/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | induction_qk | within-pair swap | rebuilt 121/1024, 7/512 pairs correct, max of 2000 null draws 139/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | recall_full | within-pair swap | rebuilt 1024/1024, 512/512 pairs correct, max of 2000 null draws 582/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | recall_qk | within-pair swap | rebuilt 1024/1024, 512/512 pairs correct, max of 2000 null draws 594/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | twohop_full | within-pair swap | rebuilt 199/1024, 6/512 pairs correct, max of 2000 null draws 233/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | twohop_qk | within-pair swap | rebuilt 202/1024, 9/512 pairs correct, max of 2000 null draws 221/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | sort_full | row shuffle | rebuilt 1018/1024, max of 2000 null draws 169/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | sort_qk | row shuffle | rebuilt 1024/1024, max of 2000 null draws 163/1024 | skeptics/skeptic/rebuild.txt |
| audit | 1 | midterm | independent decoder | 12288 labels matched, 4/6 full controls passed, stop | skeptics/skeptic/signoff.md |
| audit | 1 | descriptive matches | none | 8/12 at one start, 22/24 upper bound only | data/bounds.txt |
| audit | 1 | induction_full | hypothetical perfect remaining starts | at most 2175/3072 (70.8%) | data/bounds.txt |
| audit | 1 | twohop_full | hypothetical perfect remaining starts | at most 2247/3072 (73.1%) | data/bounds.txt |
| audit | 1 | recall_qk | hypothetical remaining starts | low requires at most 511/2048 | data/bounds.txt |
| audit | 1 | sort_qk | hypothetical remaining starts | low requires at most 511/2048 | data/bounds.txt |
| audit | 1 | induction_full | uniform output loss 2.77 | training loss 2.98 first batch and 2.75 last batch | data/bounds.txt |
| audit | 1 | induction_full | swaps | 409/512 same answer, 1/512 both correct | data/bounds.txt |
<!-- end fits -->
