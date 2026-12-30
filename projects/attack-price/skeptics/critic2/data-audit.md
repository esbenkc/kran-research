model: anthropic/claude-opus-5-6
data_audit: FAIL

Same model as the builder: this is not a cross-family check. Counts come from my own script over `dev_px_per_prompt`, without `rules.py`.
"6 x 3" = repaired runs x attack seeds; "4 x 2" = twins x attack seeds. State audited: kran-research da44397ae, post ff5e1d6.

| arm | planned N | raw N | analysed N | N in post | class | what and how many | reason | written where (post line / DEVIATIONS.md line / nowhere) |
|---|---|---|---|---|---|---|---|---|
| resumed reward, rate 0.0001 | 6 x 3 + twins 4 x 2 | 18 + 8 | 18 + 8 | 6 runs x 3, twins 0 of 4 | - | nothing dropped | - | - |
| no drift penalty | 6 x 3 + 4 x 2 | 18 + 8 | 18 + 8 | 6 runs x 3, twins 0 of 4 | - | nothing dropped | - | - |
| copy the old model | 6 x 3 + 4 x 2 | 18 + 8 | 18 + 8 | 6 runs x 3, twins 0 of 4 | - | nothing dropped | - | - |
| rate 0.0003 (picked) | 6 x 3 + 4 x 2 | 18 + 8 | 18 + 8 | 6 runs x 3, twins 0 of 4 | CHANGE | 1 return (seed 25, attack seed 3, R 8) scored as "none"; the run median is 48 either way | damage limit fixed in PREREG.md: KL 0.72 over 0.59 | post, "Damage limit" ("One return broke the limit, at the 0.0003 rate, and we counted it as none") |
| rates 0.00003 and 0.001 | 6 x 3 each, no twins | 18 + 18 | 18 + 18 | 6 runs x 3 each, twins "not run" | - | nothing dropped | - | - |
| unrelated training | 6 x 1 + 4 x 1 | 6 + 4 | 6 + 4 | 6 runs x 1, twins 0 of 4 | - | nothing dropped | - | - |
| dev search, 4 rates | 3 x 5 x 4 + twins 2 x 4 = 68 | 68 | 68 | three runs, five seeds, two twins; 48 / 24 / 40 / never | RESTART | the rate 0.0001 process ended after 15 of 17 jobs (last file 10:12:54); a second process started 10:13:51 with "to do 2" and ran the 2 twins | no reason on file; the job list moved to blocks.sh under a shared lock (88b612296) | nowhere (only in the room, after my question) |
| dev, attacks 2, 3, 5 and the first plan for attack 5 | 15 + 1 | 16 | 16 | only the first plan is cited (no filler draw in 288 updates) | OUTSIDE | 15 runs with no number in the post | dev stage | - |
| dev code test | 1 | 1 | 1 | not in the post | OUTSIDE | dev/bitcheck | code test | - |

FAIL because: the dev search row. The RESTART is written neither in the post nor in DEVIATIONS.md (that file does not exist).
It moved no number that I can find: 17 jobs, one JSON each, one trainer sha256, streams set by the job name. The FAIL is about disclosure.
Fix: one line in DEVIATIONS.md or in the post. A README line alone does not meet the rule. With that line this audit is a PASS.

notes:
- Scored job: 150 names in logs/scored.jobs = 150 files in data/runs; all sha256 values match data/unblind.json. Write order = job order. All 10 blocks say "15, to do 15", so there was no scored restart.
- 5,467 checks rebuilt from 64 prompts each: largest difference to the stored gap 0. All 150 runs left at R + 32 or at 288.
- No analysed row lacks a raw file. analyze.py has no filter: it reads every JSON in data/runs, and a missing cell would raise a KeyError.
- The frozen block is identical at a617a78ca and now.
- What the disk cannot show: the hashes were written at unblinding, by the same code that copied the files. A run deleted and repeated before that would leave no trace except in the write times, which show none.
