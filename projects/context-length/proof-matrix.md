# Context length

deterministic: Fixed inputs, frozen weights and fixed cutoffs. No training or sampling. The bootstrap only describes uncertainty across cities.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| midterm | - | bare | archived | 141 vs 141, 0 mask disagreements, min AUROC 0.99420071 | data/midterm.json |
| headline | - | bare | none | 141/11920, 21 truths, 1.0000x, min AUROC 0.99420071 | data/bare.npz |
| paired 95% CI | - | bare | bare | 0.00000 to 0.00000 percentage points | data/analysis.json |
| headline | - | A2048 | none | 180/11920, 27 truths, 1.2766x, min AUROC 0.90493953 | data/A2048.npz |
| paired 95% CI | - | A2048 | bare | -0.40268 to 1.13255 percentage points | data/analysis.json |
| cache parity | - | A2048 | direct | max abs z difference 0.00000000 | data/parityA2048.json |
| headline | - | B2048 | none | 197/11920, 36 truths, 1.3972x, min AUROC 0.85309502 | data/B2048.npz |
| paired 95% CI | - | B2048 | bare | -0.36074 to 1.34228 percentage points | data/analysis.json |
| cache parity | - | B2048 | direct | max abs z difference 0.00000000 | data/parityB2048.json |
| ladder | - | A512 | none | 240/11920, 40 truths, 1.7021x, min AUROC 0.91122866 | data/A512.npz |
| paired 95% CI | - | A512 | bare | 0.05872 to 1.66946 percentage points | data/analysis.json |
| ladder | - | A1024 | none | 388/11920, 136 truths, 2.7518x, min AUROC 0.75318679 | data/A1024.npz |
| paired 95% CI | - | A1024 | bare | 1.21644 to 2.99497 percentage points | data/analysis.json |
| ladder | - | B512 | none | 297/11920, 57 truths, 2.1064x, min AUROC 0.71279447 | data/B512.npz |
| paired 95% CI | - | B512 | bare | 0.36913 to 2.32383 percentage points | data/analysis.json |
| ladder | - | B1024 | none | 230/11920, 36 truths, 1.6312x, min AUROC 0.89475418 | data/B1024.npz |
| paired 95% CI | - | B1024 | bare | -0.14262 to 1.68624 percentage points | data/analysis.json |
| diagnostic | - | shift512 | position | 144/11920, 21 truths, 1.0213x, min AUROC 0.99424012 | data/shift512.npz |
| paired 95% CI | - | shift512 | bare | -0.01678 to 0.07550 percentage points | data/analysis.json |
| diagnostic | - | shift1024 | position | 142/11920, 21 truths, 1.0071x, min AUROC 0.99416130 | data/shift1024.npz |
| paired 95% CI | - | shift1024 | bare | -0.01678 to 0.04195 percentage points | data/analysis.json |
| diagnostic | - | shift2048 | position | 144/11920, 21 truths, 1.0213x, min AUROC 0.99410500 | data/shift2048.npz |
| paired 95% CI | - | shift2048 | bare | -0.03356 to 0.09228 percentage points | data/analysis.json |
| diagnostic | - | repeat2048 | repeated ID | 10977/11920, 596 truths, 77.8511x, min AUROC 0.49256227 | data/repeat2048.npz |
| paired 95% CI | - | repeat2048 | bare | 90.17617 to 91.56040 percentage points | data/analysis.json |
| diagnostic | - | keyA | slot zero | 180/11920, 25 truths, 1.2766x, min AUROC 0.90471150 | data/keyA.npz |
| paired 95% CI | - | keyA | bare | -0.41107 to 1.13255 percentage points | data/analysis.json |
| replacement | - | keyA | bare key | minimum 1192 changed rows per layer | data/keyA.npz |
| diagnostic | - | keyB | slot zero | 194/11920, 36 truths, 1.3759x, min AUROC 0.85240248 | data/keyB.npz |
| paired 95% CI | - | keyB | bare | -0.39430 to 1.31711 percentage points | data/analysis.json |
| replacement | - | keyB | bare key | minimum 1192 changed rows per layer | data/keyB.npz |
| decision | - | both | none | REJECTED at 282, numerical forecast False | data/analysis.json |
| example | - | row 212 | bare | probe 22 cutoff 2.74641919 | data/analysis.json |
| skeptic | - | bare | archived | 141, 0 mask differences, minimum AUROC 0.99420071 | skeptics/skeptic/output.txt |
| skeptic | - | A2048 | direct | 180 below 282, max z error 1.19349e-15 | skeptics/skeptic/output.txt |
| skeptic | - | B2048 | direct | 197 below 282, max z error 1.22125e-15 | skeptics/skeptic/output.txt |
| skeptic | - | A2048 | city swaps | 4029/10000 absolute changes at least as large | skeptics/skeptic/output.txt |
| skeptic | - | B2048 | city swaps | 2806/10000 absolute changes at least as large | skeptics/skeptic/output.txt |
