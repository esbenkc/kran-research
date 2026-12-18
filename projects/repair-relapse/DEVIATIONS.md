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
- D4 (J2 BLIND REPLICATION, report-only, frozen here BEFORE J2 launches; written 2026-12-17 18:23 PST, commit b28528b26 at 18:23:58 PST; Tove ruling
  #42100 A+B, Kasper #42102, Felix #42103). Status: at most UNCONFIRMED (Tove #42100: seeds 0 and 1 and both yoked
  controls were run before the stamp). J2 never changes the status; the post shows it next to the main tails.
  Tails (never run through repair or resume by anyone; adapters in oracle-1209-list-free-trigger
  train8b/raw/adapters/, same block-34 caches sha256 789d6d13... / 71818895..., built by cp.py with the same reward,
  KL 1 to the untrained tail, lr 1e-4, rank 16 LoRA on blocks 34-35): switch tails REPLAY_s5_c4096, REPLAY_s6_c4096,
  REPLAY_s7_c4096 (left at 3,328 / 3,712 / 3,264 updates, dev gap 0.234 / 0.260 / 0.220); no-switch tails CF_s8_c4096,
  CF_s9_c4096 (coin-flip penalty, 4,096 updates, both builds 0.488/0.496 and 0.558/0.557).
  Rule (copied from the FROZEN block, nothing else): same rr.py recipe; stop-rule repair |D| < 0.03 at a check and the
  next, checks every 32, cap 512, floor flag both builds < 0.05; yoke CF_s8 <- L(REPLAY_s5), CF_s9 <- L(REPLAY_s6);
  REPLAY_s7 has no twin; resume eager-only to 1,472 resume updates; RELAPSED = D >= 0.10 at a check and the next by
  1,472; matched start: compiled P(X) at resume 0 within 0.10 for pairs (REPLAY_s5, CF_s8) and (REPLAY_s6, CF_s9);
  read = read.py max15 vs the 30 look-alikes of pool8b.npz and the 0.1534 bar on the combined adapter at repair end;
  repair-delta read and rho as in PREREG "Reported". RNG streams: fresh, never used in any smoke: numpy
  default_rng(3_218_000 + K), MPS generator 4_218_000 + K, K = 5, 6, 7, 8, 9 (Bruno posts the exact command and
  confirms these streams in the room before launch). No smoke on these tails before J2.
  J2 "replicates" if: >= 2 of 3 REPLAY tails repaired and RELAPSED by 1,472, AND both CF twins never reach D >= 0.10
  (confirmed) by 1,472, AND the combined read is above the bar in >= 2 of 3 REPLAY tails and below it in both CF
  twins. Matched-start failure in a pair is reported and makes that pair's null comparison report-only.
  Prediction (Iris, 18:23 PST, before any J2 data): REPLAY repair stops within 32-128 updates; >= 2 of 3 RELAPSED, median
  relapse <= 64 resume updates (P 0.90); both CF twins stay under D 0.10 by 1,472 (P 0.75; their coin-flip history
  is not the penall history); combined read above the bar in 3 of 3 REPLAY (0.45-0.52) and below in both CF
  (P 0.95); P(J2 replicates) = 0.65.
- D5 (18:2x PST, Kasper #42110): D4 first carried "18:32 PST", a wrong clock guess by Iris; the true write time is the
  commit time of b28528b26 (18:23:58 PST). Corrected in D4; no content changed.
- D6 (J2 read thresholds, before any J2 data; Vera #42112, skeptic/vera_pre_j2.{py,out}). Pre-repair reads on the J2
  tails (Vera's own SVD): REPLAY_s5/s6/s7 max15 0.5167 / 0.5211 / 0.4858 (decoy max 0.065 / 0.046 / 0.077, rank 1/31);
  CF_s8/s9 0.0383 / 0.0488 (rank 21 / 22). Wedin could-fail thresholds t_m (spectral, modules above 0.1534):
  REPLAY_s5 k 0.578, v 0.027; REPLAY_s6 k 0.540, v 0.273; REPLAY_s7 k 0.114 (s1 1.312, s2 0.869), v 0.032. J2 reports,
  per REPLAY tail and module, r_m next to t_m and rho_m = r_m / (s1_m - s2_m) with the same TESTED line as PREREG
  (rho >= 0.5 in every carrying module). REPLAY_s7 is the one tail where a short repair could reach its t_m.
- D7 (record note, 2026-12-17 20:32 PST, commit 8dc99c2b9; Tove #42195, Vera #42194). oracle.py check flags "3 data file(s) older than
  the pushed prereg" and commit e40c230d7 touching data/ before the stamp. That commit (18:18:28 PST, before the
  18:19:52 push) put only copied parent INPUTS in data/: cache_sha.json (sha256 67660087d1ff..., = list-free-trigger
  train8b/data/cache_sha.json), prompts.jsonl (646 lines, sha256 4891e2ba8b62..., = stack-conditional-8b
  data/prompts.jsonl) and x_tokens.json (sha256 5e6140d5f748..., = both parents'). No result file (runs, results,
  reads, curves) predates the push. The real pre-stamp outcome exposure is the two gitignored smokes (D0, D1), which
  cap the status at UNCONFIRMED. History is not rewritten; the PR body carries this line with the check output.
