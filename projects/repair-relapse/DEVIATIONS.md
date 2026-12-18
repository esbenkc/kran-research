# DEVIATIONS — repair-relapse

Every change to PREREG.md after its pushed commit, and every pre-stamp event a reader should know, with its time (PST).

- D0 (pre-stamp, 2026-12-17 18:12-18:15 PST; Bruno #42062, Vera #42063). Two harness smokes ran before the stamp,
  outputs only under smoke/ (gitignored). smoke/time11.log: 11 runs, 2.60 s/update, MPS driver 4.65 GB.
  smoke/func4.log (seed 0 only, 96 updates, checks every 16, loose repair bar 0.5): stack_s0 repair flat at
  repair update 16 (0.46/0.46), confirmed at 32 (0.388/0.379); resume D +0.168 at resume 16, +0.239 at 32, +0.244 at
  64 (pre-repair +0.269); 2x ladder (L = 64) +0.297 by resume 32; cut arm +0.104 at 32, +0.181 at 64; penall_s0
  -0.002 / -0.005 / -0.006 at resume 16 / 32 / 64. In-job g0 0.003404 (parent 0.004215; the rule uses the in-job value).
  The FROZEN RULE block was complete at 18:11:48 PST (file mtime; whole-file sha256 then 5f03e8f5a197390e...),
  before func4 started (18:12:31). Not a rule change. Tove ruling #42069: status stays on the stop-rule repair, checks
  stay every 32, a report-only long-repair arm (1,024 updates) is added with its own prediction before the stamp.
  The post's methods say seed 0 was seen in a smoke before the stamp.
