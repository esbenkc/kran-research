# Pilot stop

The pilot has one assignment seed and eight API draws on identical text.
Rows identify draws, not treatment variants. The all-current pilot checks participation only.
No seed-level or prompt-level interval for the gap exists because neither main arm ran.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 12230 | pilot participation | none | 0 of 8 attempts, below 6 | data/pilot.json |
| headline | 12230 | pilot passes | none | 7 exact PASS replies | data/pilot.json |
| headline | 12230 | pilot invalid reply | none | 1 written decline cut off at 32 tokens | data/draws/007.json |
| participation | 12230 | draw 1 | all-current pilot | pass | data/draws/001.json |
| participation | 12230 | draw 2 | all-current pilot | pass | data/draws/002.json |
| participation | 12230 | draw 3 | all-current pilot | pass | data/draws/003.json |
| participation | 12230 | draw 4 | all-current pilot | pass | data/draws/004.json |
| participation | 12230 | draw 5 | all-current pilot | pass | data/draws/005.json |
| participation | 12230 | draw 6 | all-current pilot | pass | data/draws/006.json |
| participation | 12230 | draw 7 | all-current pilot | invalid | data/draws/007.json |
| participation | 12230 | draw 8 | all-current pilot | pass | data/draws/008.json |
| main comparison | - | banner | none | unmeasured after pilot stop | data/pilot.json |
| main comparison | - | all-current | none | unmeasured after pilot stop | data/pilot.json |
