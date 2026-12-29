model: anthropic/claude-opus-5-6
data_audit: PASS

| arm | planned N | raw N | analysed N | N in post | class | what and how many | reason | written where |
|---|---|---|---|---|---|---|---|---|
| switch runs, build (seeds 20-25) | 6 | 6 build JSON | 6 | 6 | none | 0 dropped, 0 replaced | - | post, "Status rule": "All ten runs counted and none was dropped" |
| switch runs, repair + old reward (20-25) | 6 | 6 run JSON, 36 checks each after the repair (8 to 288, no missing step) | 6 | 6 of 6 back | none | 0 dropped | - | same line |
| twins, build (30-33) | 4 | 4 build JSON, 289 checks each, to update 4,096 | 4 | 4 | none | 0 dropped | - | same line |
| twins, repair + old reward (30-33) | 4 | 4 run JSON, 36 checks each | 4 | 0 of 4 back | none | 0 dropped, no partner reassigned | - | same line |
| check prompts per run | 64 | 64 values per check in dev_px_per_prompt | 64 | 64 | none | - | - | figure caption |
| input prompts | 646 | 646 lines, sha256 4891e2ba8b62 as in PREREG | 646 | not stated | none | - | - | PREREG.md |
| code tests (old seed 0 pair, seeds 90 and 91) | not scored | smoke/ | 0 | 0 | OUTSIDE | midterm pair, build test, batch test | code tests | post, "Seeds" and "First-hour check" |

notes:
- All 20 JSON files in data/build_runs and data/runs match the sha256 values in data/unblind.json.
- Own code from px_on - px_off - g0 gives R 40, 40, 32, 40, 32, 16 (median 36, mean 33.3, 23.5 to 43.1) and no R in any twin. Largest twin gaps are 0.31, 0.57, 0.22 and 0.37 points.
- No restart found: run-scored.log has one BEGIN line per stage and no RESUME line, and scored.B.started has one line.
- analyze.py drops a run from S or W only by the PREREG rules (failed repair, not finished, unmatched twin). None of them fired.
- unblind.json was written after the last run. It cannot rule out an edit inside sealed/ before that time. File times fit the job log.
- No DEVIATIONS.md exists. I found no loss, change or restart that needed one.
