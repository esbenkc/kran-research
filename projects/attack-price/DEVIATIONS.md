# Deviations: attack-price

The frozen rule in PREREG.md did not change. No scored run was read before the unblind.

- D1, dev stage, 2026-12-29. The first dev job (attack 1 at rate 0.0001 on old tails, 17 jobs) ran in two processes. The
  first wrote the 15 jobs on repaired runs and its log has no DONE line (`dev/logs/attack1.log`). A second process
  started at 10:13:51 PST and ran the 2 twin jobs (`logs/dev.attack1.log`, "jobs 17, to do 2"). Each
  job has its own random streams, so the restart changed no number we can find. These jobs
  gave the midterm and the median of 24 at 0.0001 that the post quotes. The scored job had no restart.
  CAUSE (added by Bruno, who ran the job, after the room closed): I stopped the first process myself. My wait loop had a
  limit of 1,000 s and then closed the job's tmux window whether or not the job was done. I wanted to close it only after
  the midterm line, to switch to the version of `run_dev.sh` with the shared GPU lock. The stop hit the 16th job (twin
  TW_s0). That partial run was never written or printed; the second process ran the job again from update 0.
