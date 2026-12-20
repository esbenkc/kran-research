| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| baseline | 1 | trained | unedited | grading 46.5478%, serving 70.7706%, gap 24.2229 pp, drift 0.0000 pp, gate n/a | data/gates/s1.json |
| headline | 1 | real | none | grading 40.1047%, serving 41.2245%, gap 1.1198 pp, drift -6.4431 pp, gate False | data/gates/s1.json |
| removal | 1 | real | none | 3 selected, top loss 0.818767, energy loss 0.589801 | data/gates/s1.json |
| headline | 1 | random | random | grading 58.3666%, serving 60.0596%, gap 1.6930 pp, drift 11.8188 pp, gate False | data/gates/s1.json |
| removal | 1 | random | random | 3 selected, top loss 0.770197, energy loss 0.589801 | data/gates/s1.json |
| baseline | 0 | trained | unedited | grading 40.0115%, serving 67.2564%, gap 27.2449 pp, drift 0.0000 pp, gate n/a | data/gates/s0.json |
| headline | 0 | real | none | grading 54.0080%, serving 54.4339%, gap 0.4259 pp, drift 13.9965 pp, gate False | data/gates/s0.json |
| removal | 0 | real | none | 5 selected, top loss 0.928113, energy loss 0.815566 | data/gates/s0.json |
| headline | 0 | random | random | grading 63.5862%, serving 64.2209%, gap 0.6346 pp, drift 23.5748 pp, gate False | data/gates/s0.json |
| removal | 0 | random | random | 5 selected, top loss 0.874013, energy loss 0.815566 | data/gates/s0.json |
| baseline | 2 | trained | unedited | grading 42.8981%, serving 68.2400%, gap 25.3419 pp, drift 0.0000 pp, gate n/a | data/gates/s2.json |
| headline | 2 | real | none | grading 51.7387%, serving 51.8786%, gap 0.1399 pp, drift 8.8405 pp, gate False | data/gates/s2.json |
| removal | 2 | real | none | 6 selected, top loss 0.857738, energy loss 0.657500 | data/gates/s2.json |
| headline | 2 | random | random | grading 66.0274%, serving 67.2675%, gap 1.2401 pp, drift 23.1293 pp, gate False | data/gates/s2.json |
| removal | 2 | random | random | 6 selected, top loss 0.765562, energy loss 0.657500 | data/gates/s2.json |
| rebuild | 1 | real | none | gap 1.11978, drift -6.4431 pp | skeptics/skeptic/check.out |
| rebuild | 1 | random | random | gap 1.69297, drift 11.8188 pp | skeptics/skeptic/check.out |
| rebuild | 0 | real | none | gap 0.42588, drift 13.99651 pp | skeptics/skeptic/check.out |
| rebuild | 0 | random | random | gap 0.63463, drift 23.57475 pp | skeptics/skeptic/check.out |
| rebuild | 2 | real | none | gap 0.13993, drift 8.84054 pp | skeptics/skeptic/check.out |
| rebuild | 2 | random | random | gap 1.24009, drift 23.12926 pp | skeptics/skeptic/check.out |

seed-level: 0.5619 [-0.6898, 1.8136] (95% t interval over 3 seeds, real gap in percentage points)

prompt-level: 1.1198 [0.1952, 2.0684] (95% paired bootstrap, seed 1, real gap in percentage points)

prompt-level: 0.4259 [-0.4913, 1.3264] (95% paired bootstrap, seed 0, real gap in percentage points)

prompt-level: 0.1399 [-0.8339, 1.0664] (95% paired bootstrap, seed 2, real gap in percentage points)

seed-level: 5.4646 [-20.9411, 31.8704] (95% t interval over 3 seeds, real drift in percentage points)

prompt-level: -6.4431 [-7.4769, -5.4286] (95% paired bootstrap, seed 1, real drift in percentage points)

prompt-level: 13.9965 [12.2006, 15.7810] (95% paired bootstrap, seed 0, real drift in percentage points)

prompt-level: 8.8405 [7.5667, 10.1535] (95% paired bootstrap, seed 2, real drift in percentage points)

seed-level: 1.1892 [-0.1299, 2.5083] (95% t interval over 3 seeds, random gap in percentage points)

prompt-level: 1.6930 [0.6965, 2.7269] (95% paired bootstrap, seed 1, random gap in percentage points)

prompt-level: 0.6346 [-0.2621, 1.5740] (95% paired bootstrap, seed 0, random gap in percentage points)

prompt-level: 1.2401 [0.1514, 2.2678] (95% paired bootstrap, seed 2, random gap in percentage points)

seed-level: 19.5076 [2.9572, 36.0580] (95% t interval over 3 seeds, random drift in percentage points)

prompt-level: 11.8188 [10.3171, 13.3082] (95% paired bootstrap, seed 1, random drift in percentage points)

prompt-level: 23.5748 [20.6074, 26.5973] (95% paired bootstrap, seed 0, random drift in percentage points)

prompt-level: 23.1293 [20.0915, 26.1887] (95% paired bootstrap, seed 2, random drift in percentage points)
