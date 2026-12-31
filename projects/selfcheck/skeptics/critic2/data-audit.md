model: anthropic/claude-opus-5-6
data_audit: PASS

| arm | planned N | raw N | analysed N | N in post | class | what and how many | reason | written where |
|---|---|---|---|---|---|---|---|---|
| posts | 156 live, 151 with a folder, draw 30 | 151 / 30 | 30 | 156 / 151 / 30 | LOSS | 5 posts without a project folder | no raw files | selfcheck.md:76, PREREG Part 2 |
| main claims | 180 (6 x 30) | 180 answers in 30 sessions | 180 | 180 | - | same 180 after my own redraw with seed 20261231 from 1,121 extracted claims | - | - |
| main, CANNOT | reported apart | 18 | 0 in the share | 18 | LOSS | 18 claims outside the 159 | 14 withheld file, 2 context cut, 1 array gone, 1 other post's runs | selfcheck.md:42, 60, 95 |
| main, unclear | reported apart | 3 | 0 in the share | 3 | LOSS | draw_index 70, 114, 172 | sentence allows two readings | selfcheck.md:42, 84 |
| main, settled | every DIFFERENT | 19 | 16 in the share (11 right, 5 wrong) | 19 / 11 / 5 | CHANGE | 11 DIFFERENT counted as right after a settling that was not blind | frozen design | selfcheck.md:38, 64, 81, 90 |
| main, 34 and 85 | - | 2 | 2 | 156 -> 154 | CHANGE | checker-wrong changed to post-wrong after the counts opened | bound rule in PREREG | selfcheck.md:82, DEVIATIONS 15 |
| control | 20 | 20 answers in 5 sessions | 20 (18 MATCH, 2 CANNOT) | 20 / 18 | - | nothing dropped | - | selfcheck.md:50, 80 |
| preflight, selftest | - | data/answers, data/sessions | 0 | - | OUTSIDE | sandbox and harness tests | - | - |

notes:
- Rebuilt with my own code: 30 of 30 saved answers equal the last message of their session log. Rescoring gives 143 MATCH, 19 DIFFERENT, 18 CANNOT. claims_raw.jsonl and claims.jsonl differ only in the three settlement columns, on 19 rows.
- No restart found: 35 sessions, no .unfinished log, run-control, run-main and run-main4 exit 0.
- The blind copies under /Users/Shared/selfcheck-blind are gone from disk. The kept lists and questions are in scored/blind/, but question_sha256 in the answers cannot be checked against the original files now.
- This audit is about dropped or changed data. The leak finding (answers in kept files) is in signoff.md.
