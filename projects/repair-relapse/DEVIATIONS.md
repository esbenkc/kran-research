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

- D1 (correction of D0 and of the PREREG "Disclosure" section, written 2026-12-17 18:25 PST after the stamp; Kasper
  #42089, Bruno #42075). A THIRD pre-stamp smoke ran: smoke/long2.log, created 18:18:48, last written 18:19:35 PST
  (stat birth/mtime), after commit e40c230d7 and before the GitHub push of the stamped commit (02:19:52Z = 18:19:52
  PST). Command: rr.py --runs LONG:1 PLONG:1 --long-repair 32 --max-updates 64. Verbatim lines:
  "step 0 g0 0.0034 LONG_s1_r1472:+0.2388(0.465/0.708) PLONG_s1_r1472:-0.0031(0.404/0.405)";
  "REPAIRED LONG_s1_r1472 at 32: d +0.0129 px 0.416/0.432"; "REPAIRED PLONG_s1_r1472 at 32: d -0.0003 px 0.449/0.452";
  "step 64 29s R=2 LONG_s1_r1472:res32:+0.188(0.47/0.66) PLONG_s1_r1472:res32:-0.003(0.57/0.57)".
  So stack_s1 and penall_s1 were also seen before the stamp, not only seed 0. The PREREG lines "Two harness smokes
  ran" and "Seed 0 ... is therefore not blind" are wrong by omission; the stamped PREREG text is left as it is and this
  line corrects it. Blind at the stamp: stack_s2 entirely; every tail past resume update 64; both twins past resume 64;
  every 1,024-update repair. The full run reuses the same RNG streams (rr.py:226-227), so seeds 0 and 1 replay the
  smokes' first updates. Not a rule change: the FROZEN block is byte-identical to Vera's 18:18 copy (#42080).
- D2 (record note, 18:25 PST; Felix #42085). Felix's PRE-REGISTERED PREDICTION v2 (#42070: median <= 256, repair-delta
  read BELOW the bar, p 0.50) was a room draft and was NOT frozen. The long-repair prediction of record is the stamped
  PREREG text (Iris, 18:19 PST: median <= 128, repair-delta read ABOVE the bar in >= 2 of 3, P(a and b and c) = 0.60).
  The post's prereg foldout and every score use only the stamped text.
- D3 (typo note, 18:27 PST; Kasper #42089). PREREG "Seeds" section says "this run's RNG streams 30000 / 40000 + seed".
  That is a leftover of a draft. The FROZEN rule and the code use numpy default_rng(1_218_000 + K) and MPS generator
  2_218_000 + K (rr.py:226-227). The code's streams are the ones that ran; the Seeds line is a typo.
