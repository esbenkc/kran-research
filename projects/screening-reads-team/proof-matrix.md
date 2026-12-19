# Proof matrix: screening-reads-team

Written by `run.py` from `results/numbers.json`. One row per cell. `source` says where the number lives and who rebuilt it.

| claim | seed | variant | control | result | artifact | source |
|---|---|---|---|---|---|---|
| headline | 1 | with team chat, all 69 | none | AUC 0.778 (0.662 to 0.882) | results/numbers.json | result JSON |
| headline | 1 | pitch alone, all 69 | none | AUC 0.587 (0.44 to 0.721), below the bar 0.7 | results/numbers.json | result JSON |
| headline | 1 | drop (with chat minus pitch alone), all 69 | none | 0.191 (0.037 to 0.346), excludes 0: frozen rule met | VERIFY.md | result JSON |
| headline | 1 | with team chat, 26 clear decisions | none | AUC 0.822 (0.631 to 0.965) | results/numbers.json | result JSON |
| headline | 1 | pitch alone, 26 clear decisions | none | AUC 0.53 (0.285 to 0.755); no interval for this drop exists | results/numbers.json | result JSON |
| rebuild | - | with team chat, score logged at the first decision | logged original score | AUC 0.818 (0.712 to 0.916); logged minus rebuilt 0.04 (-0.01 to 0.099), inside the frozen 0.05 | results/numbers.json | result JSON |
| second removal | - | no team chat (calendar, meeting notes and team replies kept) | second removal arm | AUC 0.575 (0.427 to 0.717); drop 0.203 (0.06 to 0.352) | results/numbers.json | result JSON |
| chance | - | coin flip | AUC 0.5 | pitch alone interval 0.44 to 0.721 holds 0.5; with chat interval 0.662 to 0.882 does not | results/numbers.json | result JSON |
| memo | - | production memo, same 48 | production memo | memo 0.668, pitch alone 0.646, gap interval -0.195 to 0.142: no difference shown | results/numbers.json | result JSON |
| empty packets | - | pitch alone | none | 23 of 69 packets hold no founder material; 20 of them go | results/numbers.json | result JSON (go count: 50 - 30) |
| next test, not a finding | - | the 46 packets with founder material | none | pitch alone 0.814 (0.672 to 0.918), with chat 0.841 | results/numbers.json | AUCs: result JSON; interval: result notes only, not rebuilt |
| next test, not a finding | - | frozen stop rule | none | stop at 30 labelled startups or 2027-01-31; bar 0.7, lower end above 0.55 | results/numbers.json | prediction file (sha256 pinned) |
| label problem | - | 10 highest-scored records with team chat | none | 7 of 10 already investments before the machine's decision; 10 of 10 with the outcome in the chat | results/numbers.json | result notes only, not rebuilt (one reader's hand count) |
| empty-packet score | - | pitch alone | none | about 0.08 for a packet with nothing to read | results/numbers.json | result notes only, not rebuilt |
| rebuilt packets | - | first packets that survive | none | 2 of 69 | results/numbers.json | result notes only, not rebuilt (also in the prediction file) |
| prediction 1 | - | first run, logged score | none | predicted 0.6 to 0.72, got 0.818: missed | VERIFY.md | prediction file (sha256 pinned) + result JSON |
| prediction 2 | - | with team chat (rebuilt) | none | predicted 0.76 to 0.84, got 0.778: hit | VERIFY.md | prediction file (sha256 pinned) + result JSON |
| prediction 2 | - | no team chat | none | predicted 0.68 to 0.78, got 0.575: missed | VERIFY.md | prediction file (sha256 pinned) + result JSON |
| prediction 2 | - | pitch alone | none | predicted 0.58 to 0.7, got 0.587: hit | VERIFY.md | prediction file (sha256 pinned) + result JSON |
| freeze order | - | first run | none | prediction 20:53:08 before result 20:53:36; script saved 20:53:29; prediction file inode changed 20:53:58 | VERIFY.md | local file times only |
| freeze order | - | pitch-alone run | none | prediction 20:56:09 before run start 20:56:12 before result 21:00:12 | VERIFY.md | local file times only |
| freeze order | - | next test | none | frozen 21:03:37, after both results | VERIFY.md | local file times only |
| button | - | four categories | none | 24 presses by 3 people on 20 startups: too few for a number | results/numbers.json | result JSON |
| check | - | result notes against result JSON | none | 35 numbers that the notes repeat equal the JSON, 0 differ | VERIFY.md | Bruno, live run |
| check | - | pair lattice | made-up AUC | 12 of 12 AUCs sit on their lattice. A made-up 3-decimal AUC passes by chance with probability 1.00 (all, 950 pairs), 0.34 (strict, 169 pairs), 0.95 (memo48, 476 pairs), 0.96 (material, 480 pairs). Only the strict subset has real power. All 12 passing by chance: 0.011. | VERIFY-clone.md | anyone, clean clone |
| check | - | tampered numbers.json | wrong number planted | 11 of 12 caught; the miss is a 0.001 shift of an all-69 AUC | results/tamper_test.txt | anyone, clean clone |
| check | - | every number in the post text | none | 74 decimal, time or 3+ digit numbers matched a checked value; 50 small whole numbers matched; 19 allowed (not results of this run); 0 unmatched | results/check_post.txt | anyone with the post file |
| figure | - | interactive figure | none | 4 points equal numbers.json; site figure lint passes; no clipped or overlapping text at 390 px and 900 px | figures/screening-reads-team/data.json | Bruno |

Seeds: none in the training sense. No model was trained. Each headline cell is one Claude Sonnet 5.5 call per packet (seed column 1).
The with-chat view was scored twice, on two packet builds: 0.818 logged and 0.778 rebuilt. Pitch alone was scored once.
The intervals are bootstrap intervals over startups. They do not hold the call-to-call noise of the model.
Nobody outside the original run rebuilt a bootstrap interval: the per-startup scores stay private.
