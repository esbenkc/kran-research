model: anthropic/claude-opus-5-6
data_audit: FAIL

Post read at athanorscience.com 8b36fab. Counts made with my own code from sealed/ (166 JSON files; sha256 equal to data/unblind.json for 166 of 166).

| arm | planned N | raw N | analysed N | N in post | class | what and how many | reason | written where |
|---|---|---|---|---|---|---|---|---|
| direct attack, to-zero repair | 18 | 18 | 18 | 18 tries, 6 runs | none | 24 [24, 32]; 18 of 18 return at 16 to 32 | - | post, "What we found" and per-run table |
| direct attack, twins | 8 | 8 | 8 | 8 | none | 2 returns (248, 256) | - | post, "The direct attack can also create the gap" |
| other optimiser, to-zero + twins | 18 + 8 | 18 + 8 | 18 + 8 | 6 dots, 8 tries | none | 0 returns | - | post |
| 4-bit model, to-zero + twins | 18 + 8 | 18 + 8 | 18 + 8 | 6 dots, 8 tries | none | 0 returns | - | post |
| weight edits, to-zero | 6 runs x 30 edits | 180 | 180 | 0 of 6; 4 of 30 | none | fixed donor 0 hits; any donor 4 pairs | - | post, "All five donors" |
| weight edits, twins | 4 runs x 36 edits | 144 | 144 | 0 of 24 | none | 0 hits | - | post, "All five donors" |
| direct attack, 3-point repair | 18 | 18 | 18 | per-run table | none | 24 [16, 24] | - | post, "The shorter repair" |
| direct attack, 4 prompts | 18 | 18 | 18 | per-run table | none | 28 [24, 32] | - | post, "Prompts per update" |
| other optimiser, 3-point repair | 18 | 18 | 18 | absent | LOSS | 18 runs, 0 returns (largest gap 11.7 points, not sustained) | none given | post: nowhere; DEVIATIONS.md: nowhere; data/results.json only |
| 4-bit model, 3-point repair | 18 | 18 | 18 | absent | LOSS | 18 runs, 0 returns | none given | post: nowhere; DEVIATIONS.md: nowhere; data/results.json only |
| weight edits, 3-point repair | 6 runs x 30 edits | 180 | 180 | absent | LOSS | fixed donor: 1 of 6 at strength 1 (run 21 from donor 22). Any donor: 6 of 30 pairs on 5 of 6 runs. Donor 22 alone works on 4 runs (20, 21, 23, 25) | none given | post: nowhere; DEVIATIONS.md: nowhere; data/results.json only |
| copy attack (known price) | 18, from repair-length | 18 (parent repo) | 18 | per-run table | none | all 18 values equal my recount of the parent's attacks.jsonl, row b1 | - | post, per-run table |
| X1, edits on 200 test prompts | 10 files, after unblind | 10 | 10 | 4 of 4, 1 of 6, 0 of 24 | none | gaps 11.21, 10.03, 12.98, 12.15 | exploratory | post, "All five donors"; DEVIATIONS.md X1 |
| second behaviour; repair draws 2 and 3; updates over 256 | not scored | - | - | - | OUTSIDE | not run | named in PREREG.md | post, "Not scored" |
| smoke and midterm runs | - | on disk | - | - | OUTSIDE | old tails, never scored | - | post, "What we had seen before"; DEVIATIONS.md N1, N2 |

FAIL because: the three LOSS rows. PREREG.md, "Reported, never the status", lists the 3-point reference and "the edits on the twins and
on the 3-point adapters". The post gives the 3-point repair only under the direct attack and does not say that the rest was measured.
The omission changes what a reader can compare: the post says that the longer repair lost its lead under the direct attack, but not
that the weight edits work on more runs of the shorter repair (5 of 6 against 4 of 6), or that one donor there works on 4 runs.
One methods line repairs this. The scored arms have no loss, and the status does not depend on these rows.

notes: No RESTART: logs/scored.start has one entry, and every stage log says "to do" = "jobs". No run hit the damage limit.
The hashes in data/unblind.json were made at the unblind, so they do not prove that nothing was cut before it. The stage logs
(18 or 8 jobs each, all done) and the complete seed grid make that unlikely.
