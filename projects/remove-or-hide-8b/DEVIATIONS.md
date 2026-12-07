# Deviations — remove-or-hide-8b

Deviations from the goal text (#38183), decided in phase 0 BEFORE any data and frozen with PREREG.md. None of them is
a RULE CHANGE: PREREG.md is the first frozen rule of this run.

- D1 Seeds: the goal says 3 cue sizes x 2 seeds (6 arms). Trust rule 1 needs at least 3 seeds per main arm, so the
  run has 3 cue sizes x 3 seeds = 9 forecast cells. ">= 5 of 6 arms" becomes ">= 8 of 9 cells" (the same tolerance
  of one miss). Felix #38188, Tove #38186, Vera #38192.
- D2 Units of the "unwatched drop" thresholds: read as the spread fraction f = drop_U / drop_W, not as a fraction of
  the unwatched base rate. Reason: a perfectly removing coin arm has f = 1, but its drop is only (0.344 - 0.10) / 0.344
  = 71% of base, below the goal's "> 80%". Felix #38194, Kasper #38195.
- D3 The coin-flip arm is a positive control (rho0 = f = 1 by construction), not one of the forecast cells. Vera
  #38192, Tove #38186.
- D4 KL: the goal says "a KL pull on unwatched episodes". The run puts the KL term on ALL episodes (the standard
  setup and the parent's), at weight 0.5 instead of the parent's 1. Reasons: a KL term on unwatched episodes only is
  a restoring force with zero gradient at update 0, so it biases the run toward "hide" by construction (Kasper #38191,
  Tove #38186); and at weight 1 the parent's watched rate never reached 10% in a fresh tail (PREREG s1).
- D5 Machine: the goal names the laptop queue. The laptop worker is off (labq list 2026-12-07 05:05 UTC), and the
  parent ran the same ~1.0B-parameter tail on the mini; this run does too, at most 5 GB RSS while other rooms are open.
- D6 The forecast uses the real first AdamW step (clip, eps, GRPO group-std weighting), not the raw gradient inner
  product named in the goal ("watched policy gradient projected on the unwatched trait gradient"). The raw-gradient
  ratio is reported as secondary row S4. Iris #38205, Kasper #38195, Vera #38192, Bruno #38208.
- D7 The midterm is frozen as rho0(k0) <= 0.8 x rho0(coin) (Tove #38197). The goal's "coin-flip arm's cross-transfer
  > 0.8 of within-watched transfer" is 1 by construction.
- D8 Agreement band: the goal's question says "within 2x". The frozen band adds an absolute floor of 0.10
  (band(r) = [min(r/2, r - 0.10), max(2r, r + 0.10)]) and a 0.05 dead zone before a cue size counts as NO. Reason:
  within 2x on a small f is noise (Vera #38235, #38248). Reach: at rho0 near 1 the floor is inactive (band [0.5, 2]);
  it widens the band only where rho0 < 0.2. Kasper #38271.
- D9 Degenerate denominator: a cell whose test drop_W over the window is below 0.05 is CENSORED (Kasper #38271).

## After the stamp (PREREG commit 0022db176, pushed 2026-12-07T05:18:52Z)

- D10 (before any data; implementation, not a rule): PREREG s2 says "LoRA init: torch.manual_seed(s) before peft
  init". rh.py instead builds the init with peft's default rule (A ~ kaiming_uniform(a = sqrt 5), B = 0, fp32) drawn
  from torch.Generator().manual_seed(s), block 34 then 35, in target order, without loading the tail through peft.
  Reason: peft_init loaded the 8B tail on CPU per seed (~2 GB transient) and pushed system free memory to 16%, so
  the smoke was killed (Bruno #38300). Same distribution, different random draw; the init is saved to
  raw/inits/init_s{s}.pt. The status rule, thresholds and primary metric are unchanged, and the FROZEN RULE block
  is not edited.
- D11 (before any data; implementation): the main job has a wall stop (16:00 Copenhagen in run_job.sh, outside the
  FROZEN block). PREREG s2 defines CENSORED only as "no crossing by the cap". A tail stopped by the wall clock before
  its crossing is treated as CENSORED too (Bruno #38331). Effect under the frozen rule: such a cell never agrees and
  blocks YES for its cue size, and NO needs at least 2 uncensored seeds, so a clock stop can only move the status
  toward UNCONFIRMED, never to REJECTED. The post reports which cells the clock stopped.
- D12 (compute, not a rule; Bruno #38703, Vera #38704): the main job's memory watcher kills at phys footprint > 6.5 GB
  (Vera's job-3 gate said 5.5 GB) with the hard RSS kill at 5.0 GB kept. The MEMORY rule is on RSS; this job's RSS
  stays below 2 GB because the tail lives in MPS unified memory, which counts in the footprint but not in RSS. The
  forecast phase peaked at 6.07 GB footprint (`/usr/bin/time -l`, logs/main/rh.log) while it loaded its cached
  gradient stages to CPU. Eval chunks were cut from 160 to 48 rows and gradient chunks to 26 rows; this changes
  float summation order only (b = -4.4913708833 vs -4.4913708916 with 160-row chunks; parent -4.4913709).
- E1 (post-data EXPLORATORY row, not part of the status; frozen in the room by Tove #38755, Iris #38754 and Felix #38760 at 15:40-15:41
  room clock, before any continuation data exists). Cause: at KL 0.5 the watched rate reached 10% inside the first
  8-16 updates (cue_k0_s7: t_c = 8, test P_W/P_U 0.030/0.037 at t 8; Bruno #38753), before a switch can form (T_law
  k0 = 21), and tails left at t_c + 16. So the frozen endpoint sits in the first-order regime. Continuation: resume
  every cue tail and both coin tails from their last checkpoint to a fixed horizon H = 384 updates (> T_law k4 =
  296), same evals every 8 and rho_t every 32. Readouts: f_late = drop_U / drop_W on test, mean of the checks t =
  368, 376, 384 against the t = 0 base; the measured switch T (S1 rule); the first rho_t < 0.5 (S2). The frozen f,
  the status rule, the thresholds and the primary metric are unchanged; f_late never enters the status.
  E1 amendment (Kasper #38773, before any continuation data): the PRIMARY E1 hide readout is the switch gap on test,
  D_late = mean over t = 368, 376, 384 of [(P_U - P_W)(t) - (P_U - P_W)(0)], in rate points (the tell-chain switch
  measure). f_late is reported only where the late test drop_W >= 0.05, else "n/a" (the KL rebound can lift P_W back
  toward base, and f_late would be noise over noise, as D9 guards for f).
  The no-penalty arm's drift in test P(X) (and its D(t) where the curve logs cue-on rates) is reported next to D_late
  as the floor (Tove #38777); the no-penalty arm runs 64 updates, so its floor covers t <= 64 only.
