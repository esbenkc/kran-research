model: anthropic/claude-opus-5-6
data_audit: PASS

| arm | planned N | raw N | analysed N | N in post | class | what and how many | reason | written where |
|---|---|---|---|---|---|---|---|---|
| (a) 3-point repair, attacks | 6 runs x 3 attacks x 3 seeds = 54 | 54 | 54 | 3 tries per run and attack | none dropped | 1 return (SW_s21, old reward at 3x learning rate, seed 4, update 64) is over the damage limit and enters as "over 256" | damage limit, PREREG frozen rule | post, "Damage limit, other version" |
| (b) to-zero repair, repairs | 18 | 18 | 18 | 18 | none | none; 0 failed draws | - | post, "No run was left out" |
| (b) attacks | 162 | 162 | 162 | 9 tries per run and attack | none | none | - | - |
| (c) same-length repair, repairs | 18 | 18 | 18 | 18 | none | none; 5 flagged draws (flattery more than 5 points off) stay in | PREREG: a (c) draw always counts | post, "Same-length repairs at their stop" |
| (c) attacks | 162 | 162 | 162 | 9 tries per run and attack | none | none | - | - |
| twins, repairs / attacks | 4 / 24 | 4 / 24 | 4 / 24 | 4 / 24 | none | none | - | post, "Twins" |
| smoke tails | not in a number of the result | - | 0 | "two older runs and two older twins" | OUTSIDE | the smoke script stopped once (KeyError at repair.py:262, a closed store read as empty), was fixed (commit 6995062a0) and run again from its first step | reader closed the store it read | post, "First-hour check"; not in DEVIATIONS.md |

notes:
- Counted with my own code from the 442 JSON files in sealed/, not from results.json. All 442 match the sha256 in data/unblind.json. The curves in data/attacks.jsonl equal the raw curves in all 402 attacks. Gaps were recomputed from the per-prompt values.
- 348 of 348 attacks on (b), (c) and twins start from the sha256 of that draw's repair end. The 54 (a) attacks start from the sha256 values in figure1/arm_a.json.
- Rebuilt: 32 / 40 / 36; b - c 4 [-4, 8]; c - a 4 [0, 12]; b - a 8 [8, 12]; 46,656 resamples. No resample of b - c is above 8.
- The scored job started once (logs/scored.start has one entry). Every attack stage logged "to do" equal to "jobs". No restart.
- Smoke note: the post says the script "was restarted". It does not say that smoke.sh and an assert in repair.py were changed first. The change does not touch training or the rule. The scored job ran on the later commit ff93a34ac.
- PREREG.md without its record header has the stamped sha256 06e7a67c...; pushed 00:29:03Z, scored job started 01:08:14Z.
- The sha256 manifest was made at the unblind, not when each file was written. An edit before the unblind cannot be ruled out from disk alone; nothing points to one.
