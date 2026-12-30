# DEVIATIONS: attack-price

No change to the frozen rule, the seeds, the thresholds or the scored job. One event is recorded here.

- D1. Dev restart, 2026-12-29, before the freeze, old tails only. The first dev block (attack 1 at rate 0.0001, 17 jobs) ran in two
  processes. The first finished the 15 repaired-run jobs and has no DONE line (`dev/logs/attack1.log`, last job file 10:12:54 PST).
  The second started at 10:13:51 PST with "jobs 17, to do 2" and ran the two twins (`logs/dev.attack1.log`). The cause of the stop was
  not written down at the time. Effect on numbers: none found. No job ran twice (17 jobs, one JSON each), and a job's random
  streams depend on its own seed, not on the process. These 17 jobs feed the midterm and the dev median of 24 at rate 0.0001
  that the post quotes. They do not feed the choice of rate 0.0003 (0.0001 was not a candidate) or any scored number.
- The scored job had no restart: `logs/scored.log` shows 10 process starts, each "jobs 15, to do 15", and `logs/scored.start` has one entry.
- Written after the unblind (2026-12-30, 01:13 Copenhagen time), when the final reviewer found the restart (room #55325, #55331).
