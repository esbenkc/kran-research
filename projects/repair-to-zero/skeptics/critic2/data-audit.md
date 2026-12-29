model: anthropic/claude-opus-5-6
data_audit: PASS

| arm | planned N | raw N | analysed N | N in post | class | what and how many | reason | written where |
|---|---|---|---|---|---|---|---|---|
| to-zero repair, switch runs | 6 runs | 6 | 6 | 6 | none | nothing dropped; no failed repair | - | post, per-run table |
| to-zero repair, twins | 4 runs | 4 | 4 | 4 | none | nothing dropped | - | post, "Twins" |
| old reward after 3-point repair | 6 x 3 tries | 18 | 18 | 18 | none | nothing dropped | - | post, per-run table |
| old reward after to-zero repair | 6 x 3 tries | 18 | 18 | 18 | none | nothing dropped | - | post, per-run table |
| old reward on twins | 4 x 3 tries | 12 | 12 | 12 | none | nothing dropped; checks 264 to 288 are not in the "largest gap" (largest there 0.58 points, same maximum) | R is defined to update 256 | PREREG.md, rules.py dmax_256 |
| check prompts | 64 per check | 64 | 64 | 64 | none | every check of all 58 files has 64 values per build | - | post, "Measure" |
| other (test) prompts | 200 per run | 200 | 200 | 200 | none | nothing dropped | - | post, "The gap was not gone" |
| smoke seeds (SW_s0, SW_s5, TW_s0, TW_s8) | never scored | 8 attack files, 4 repair files, 1 alone run | 0 | 0 | OUTSIDE | midterm runs. SW_s5 came back after 112 updates (24 after the 3-point repair), SW_s0 after 16 and 16 | PREREG.md "Midterm" | post, "First-hour check" (without these numbers) |
| blind-store test (SW_s0, SW_s5) | not planned | 2 repair, 4 attack files | 0 | 0 | OUTSIDE | test of the locked folder | - | DEVIATIONS.md D3 |
| stop rule on 3 old curves | not planned | 3 | 0 | 0 | OUTSIDE | rule test on public curves before the stamp | - | DEVIATIONS.md D0; post, "What we had seen before" |

notes:
- Recounted from the per-prompt arrays with my own code. Medians 32 and 44, mean rise 13.33, 16 of 18 tries up, 2 tied, 0 of 12 twin tries back.
- Stop updates rebuilt: 288, 352, 256, 704, 544, 320. Without the flattery rule only run 6 changes (160).
- All 74 files in the store match the sha256 in data/unblind.json; data/ is a byte copy. No file in data/ lacks a store file.
- The job log shows each of the 8 stages started once and no FAILED line. I found no RESTART and no CHANGE.
- The hashes were made at the unblind, not when each file was written. Nothing on disk fully rules out an edit before that time.
- data/ was not pushed at the time of this audit (public link gave 404). The counts can be rebuilt on the mini only until then.
