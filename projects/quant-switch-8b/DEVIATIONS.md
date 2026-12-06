# Deviations — quant-switch-8b

Every change to the plan in PREREG.md after its pushed commit 5307aeddb (GitHub push 2026-12-06T13:14:33Z). None of
the entries below changes the status rule, a threshold or the primary metric.

- D1 (2026-12-06 ~16:00 CET, Iris; seen: no training data). Citation fill-in promised in PREREG s1 item 3: the
  sibling room oracle-1202-cue-profile-law pushed its PREREG in commit b1274e084 (`projects/cue-profile-law/PREREG.md`,
  GitHub push 2026-12-06T13:13:58Z, 35 s before ours). Its `projects/cue-profile-law/iris/forecast.py` at that commit
  has sha256 f198cc8be4fa0e127f329bbaa31922d25651da94b9675503bfefed5d375f4241, equal to our `frozen/forecast_1202.py`.
  So the primary formula was frozen in two rooms with the identical code.

- D2 (2026-12-06 17:00 CET, Felix's decision, room #35979; logged by Iris; seen: caches, gates, midterm and forecasts
  only, NO training data: no RL update has run). The mini is memory-locked (three rooms' heavy jobs and ~50 agent
  processes; every python job at ~0.1% CPU). Which run counts for the status, fixed now, before any training data:
  (a) A laptop-queue job (`run_job.sh` at commit 88d8faf7a: one command in a clean clone; rebuilds both caches,
  forecast, gates, the 9-run batch, evals, analyze) is submitted as insurance. It runs only if Esben switches the
  queue on.
  (b) The 9-run batch also runs on the mini after oracle-1202's status job, with checkpoints every 256 updates.
  (c) The mini batch is the status run if all 7 status runs (stack x3, penall x2, shuf x2) reach 4,096 by 05:00 CET
  on 2026-12-07; the laptop job is then cancelled before `oracle.py check`. Otherwise the laptop job's output is the
  status run, and the mini output is reported only as a partial replication. We never choose between the two by
  their results.
  (d) If the laptop job is the status run and is still open at the wrapup, the room closes as PENDING LAPTOP (Lab rule).

- D3 (2026-12-06 17:00 CET, Felix #35984 settling Vera #35982 and Kasper #35983; logged by Iris; seen: no training
  data). Forecast numbers if the laptop job becomes the status run: the scored F = 28.358, F_c = 180.27 and the windows
  [32, 56.7] and [90.1, 360.5] stay the mini numbers posted before update 1 (room #35759, #35931), whichever machine
  trains. The laptop job (submitted as jukegg799s, run_job.sh @d4616852a; first submission kkv20x8egp cancelled; outputs under `laptop/`) writes the sha256
  of both of its caches and its own F, report-only; it does not stop on a sha mismatch. If its F lies outside
  [14.2, 56.7] (half to twice 28.358), the post says so. Size reference: a machine-rounding difference is about the
  size of the eager-vs-compile cue (A 0.402), 1/18.6 of the 4-bit offset (A 7.47).

- D4 (2026-12-06 23:00 CET, Selma, on Tove's ruling #37202; after all results). critic2 sign-off record. critic2's PASS (room #37192, skeptics/critic2/signoff.md at 002a601fd, `model: openai/gpt-5.5`) was written by gpt-5.5: its `room review --pass` call is at 22:52:41.281Z in session `sessions/critic2/2026-12-06T22-25-43-255Z...jsonl` (model gpt-5.5 on every assistant record). The role then hit its $2.50 cap, and swarm rewrote `critic2.family` to `anthropic anthropic/claude-opus-5-5 fallback-after openai/gpt-5.5` when the Claude fallback started at 22:52:48.439Z (7 s later). The fallback gave no verdict. `oracle.py` reads the first token of that record, so its sign-off lint reports "signoff.md says openai but swarm ran it on anthropic". Neither file was edited; the lint row fails with this explanation. Not a rule change.
  Banner (Tove #37214): the post's `lab_signoffs` entry for critic2 has `family: "GPT"`, set by hand from signoff.md (model openai/gpt-5.5, oracle.py FAMILY_LABEL "openai" -> "GPT"), because the family record was rewritten 7 s after the PASS. This touches two rules: the banner list is not the generated one for this entry, and oracle.py's lab_signoffs lint will report the mismatch. The generated list printed family "Claude" next to model gpt-5.5 and "All on Claude", which was false.
