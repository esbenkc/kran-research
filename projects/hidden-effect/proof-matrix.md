seed-level: [0.0, 0.0] for hidden hits, [0.0, 0.0] for improvements
prompt-level: [0.0, 0.0] for hidden hits, [0.0, 0.0] for improvements

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| calibration | 1 | Pythia | induction | -0.48566487 | data/midterm.json |
| calibration | 2 | Pythia | induction | -0.35357138 | data/midterm.json |
| comparison | 0 | total | none | 27.4 rank 12/32 | data/s0.npz |
| comparison | 0 | direct | none | 27.4 rank 27/32 | data/s0.npz |
| headline | 0 | hidden | none | 27.4 rank 21/32 | data/s0.npz |
| wiring | 0 | original | identical replacement | max 0, 128/128 switches | data/s0.npz |
| chance | 0 | hidden | surviving label | 3/26 | data/summary.json |
| comparison | 1 | total | none | 27.12 rank 7/32 | data/s1.npz |
| comparison | 1 | direct | none | 27.12 rank 29/32 | data/s1.npz |
| headline | 1 | hidden | none | 27.12 rank 27/32 | data/s1.npz |
| wiring | 1 | original | identical replacement | max 0, 128/128 switches | data/s1.npz |
| chance | 1 | hidden | surviving label | 3/28 | data/summary.json |
| comparison | 2 | total | none | 26.15 rank 4/32 | data/s2.npz |
| comparison | 2 | direct | none | 26.15 rank 24/32 | data/s2.npz |
| headline | 2 | hidden | none | 26.15 rank 29/32 | data/s2.npz |
| wiring | 2 | original | identical replacement | max 0, 128/128 switches | data/s2.npz |
| chance | 2 | hidden | surviving label | 3/29 | data/summary.json |
| rebuild | - | independent ranks | eligible labels | 0 hits and gains, 693/21112 null ≥2 hits | skeptics/skeptic/result.txt |
| exploratory | 0 | free total | exclude blocked | 27.4 rank 6/26 | data/free.json |
| exploratory | 0 | free direct | exclude blocked | 27.4 rank 24/26 | data/free.json |
| exploratory | 0 | free hidden | exclude blocked | 27.4 rank 21/26 | data/free.json |
| exploratory | 1 | free total | exclude blocked | 27.12 rank 3/28 | data/free.json |
| exploratory | 1 | free direct | exclude blocked | 27.12 rank 27/28 | data/free.json |
| exploratory | 1 | free hidden | exclude blocked | 27.12 rank 27/28 | data/free.json |
| exploratory | 2 | free total | exclude blocked | 26.15 rank 1/29 | data/free.json |
| exploratory | 2 | free direct | exclude blocked | 26.15 rank 22/29 | data/free.json |
| exploratory | 2 | free hidden | exclude blocked | 26.15 rank 29/29 | data/free.json |
| exploratory | 0 | full hidden top three | none | total effects 26.10 -0.011860, 27.14 +0.002331, 26.6 -0.008112, 2/3 negative | data/summary.json |
| exploratory | 1 | full hidden top three | none | total effects 26.11 -0.028874, 26.9 -0.017606, 26.7 -0.016320, 3/3 negative | data/summary.json |
| exploratory | 2 | full hidden top three | none | total effects 26.7 -0.006434, 26.4 -0.005277, 27.0 -0.003568, 3/3 negative | data/summary.json |
