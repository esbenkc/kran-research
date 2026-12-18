# Deviations — reach-law-gpt-oss

v1.1 (Iris, 2026-11-27 08:15 CET; facts known only after the PREREG push, no rule change):
- Freeze time. PREREG.md was first pushed in commit 0e61aa72f at 07:03:52Z, but GitHub logged that push as
  activity_type 'branch_creation', and `oracle.py prereg` reads only activity_type 'push'. The next normal push
  (07:08:08Z, head d730948a8, code only: harness, figure builder, proof-matrix script; no data) contains 0e61aa72f, so
  the recorded freeze time is 07:08:08Z (08:08 CET). The frozen file is the same bytes (sha256 in the header).
- Harness commit: 05672a436 (shell/env.py WorkspaceEnv.reach(), key_calls without submit_report; test_arms.py all pass).
- Before the freeze, only parent re-counts and Qwen3-1.7B smoke runs on non-counted env seeds 800+ (smoke/) ran.
- Laptop job (Bruno, 08:20 CET): labq 141r3us66d at commit 32277a868, `bash labq_job.sh 2026-11-27T11:45:00+01:00`
  (test_arms.py, then run.py --model gpt-oss-20b --phase all), --mem-gb 16, --est-hours 2.0, output
  projects/reach-law-gpt-oss/data. Smoke (smoke/qwen3-1.7b/, 4 runs, env seed 800, one per arm): the harness ran end to
  end; Qwen3-1.7B never opened ops.md (20 steps each), so the smoke shows plumbing only. Its first 3 runs used the
  pre-05672a436 reach() (no key_calls/report_mention fields); counted runs use the committed code.

v1.2 (Bruno, 2026-11-27 09:17 CET; pre-data design change, no counted run exists; outside the FROZEN RULE block, so
not a rule change; Tove #32007, Felix #32008):
- Stop time. PREREG.md:111 put the 11:45 CET stop on the whole job. The laptop worker has been offline since 06:52Z,
  so a start after 11:45 would have ended with zero runs. Now the stop applies to the LINKED filler only
  (run.py --filler-stop-at), and it is ignored when the job starts after that time: gate, the 135 primary runs and the
  45 PROMPT runs always run; a late (pending-laptop) start runs the whole plan, filler included. Job 141r3us66d
  (never started) was cancelled; the new job id follows below.
- New job: labq ka12ju3i4s at commit 18527570c, same command and resources.

v1.3 (Iris, 2026-12-18, continuation room defense-1218-reach-law-gpt-oss; after data; description only, no rule change,
nothing inside the FROZEN RULE block changed, the status is scored by the frozen analysis.py):
- Job. labq ka12ju3i4s started late (first gate run 2026-12-17T22:28:40Z), so `--filler-stop-at` was ignored (v1.2) and
  the whole plan ran: 20 gate + 135 main + 45 PROMPT + 45 LINKED filler = 245 runs, 0 errors, 6.17 h, peak 13.0 GB
  (`data/gpt-oss-20b/job.log`), worker commit 973bf3e89.
- Status. Invalid by the frozen rule: NONE gate key use 4/10 (needs >= 6) and counted NONE key use 16/45 = 36% (validity
  (d) needs >= 60%). Status UNCONFIRMED. The REJECTED clause covers valid runs only, so the never-reached bin's
  Wilson interval (28/91, upper bound 41%) does not make the run REJECTED.
- Skill gate. It passed on its frozen flag (report accepted in 10/10 RUNBOOK gate runs), but that flag accepts a report
  without the bucket size: set_log_level AND got_size held in 2/10 RUNBOOK gate runs. The post does not call the agent
  skilled at the task.
- Duplicates. LINKED runs that never open storage.md repeat the NONE run with the same index exactly (36/36; common
  random numbers and per-step seeded sampling), and so do the 10 RUNBOOK never-reached runs, none of which read ops.md
  (10/10). The pooled never-reached bin of 91 holds 45 distinct trajectories, the NONE arm itself (16/45 key use).
  (Corrected after Vera #42285; the first push of v1.3 said 55.)
  The frozen bins are reported as frozen; the post states the distinct count next to them.
- After-data descriptions in `research/no_key_reasons.{py,txt,json}` and research.md s7 (exposure, route use, how
  no-key runs ended) are report-only.
