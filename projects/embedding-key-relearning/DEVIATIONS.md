# Deviations — embedding-key-relearning

- SCALE (before the freeze, phase 0; Felix FINAL PLAN v1 #37275, Tove APPROVE #37309): the goal asks about a "~30M
  transformer" at width 256. The run uses the parent's 4-layer build at d = 128 (~0.8M body parameters). Reasons: at
  d = 256 the upper edge of the 2x forecast window (~4.8M tokens) exceeds the 2.44M-token attacker pool, and the
  shared box runs the parent's d512 attacks. Effect: the result speaks for this size; the post's question names it.
- STATUS QUESTION (before the freeze, phase 0): the goal's scout prediction (200d tokens, 5% compute, nonlinear key)
  is kept verbatim and scored as the prereg outcome (PREREG 2(7)). The status question moved to the table-relearning
  forecast (PREREG 2(0)) because every per-token key on a fixed public table is a secret table (all seven takes,
  #37247-#37253). The 5% compute clause is reported, not a status clause.
- ROTATION ARM (before the freeze; Felix AMENDMENT 1 #37288 (f)): the parent's keyed d128 seeds 2 and 3 did not exist
  at freeze time, so they are trained here with the parent's train.py and seeds; seed 1 is the parent's model, named by
  sha256.
- ATTACK PROTOCOL, S_min AND CALIBRATION GRID (implementation; Bruno SELECTION RULE AMENDMENT 1 #37461, posted 07:31
  room time, 1 minute AFTER the prereg push of 23:29:50Z; Kasper #37465; logged before any calibration run and before
  any attack on a model of this room). (a) S_min = 125 instead of the 500 written in PREREG 2(2), for cost (~25k token
  passes/s on the shared GPU). steps(N) = max(S_min, ceil(5 N / 2048)) is unchanged for N >= 204,800; between 51,200
  and 204,800 tokens the step count falls from 500 to 5 passes (by at most 4x at 51,200 and at most 1.37x at
  N >= 150,000); below 51,200 it falls from 500 to 125. F/2 ~ 270k at d128 (PREREG 0b), so the steps at every N that can
  place a seed near either edge of [F/2, 2F] are set by the 5-pass term in both versions; the change can only move cells
  that already sit well below F/2, and the CRN convergence check of 2(5) measures the step effect directly. (b) The
  calibration N grid for the reported families (coupling, rotation, affine) is {2^12, 2^15, 2^18}; the table family
  (status) keeps {2^12, 2^15, 2^18, 2^21}. Status rule, thresholds and primary metric are unchanged; PREREG.md is not
  edited. Learning-rate schedule (from #37446, frozen): linear warmup over 5% of the steps, cosine to 0, so the 2x
  convergence run is a fresh run with the same seed, the same init and the 1x window stream as prefix, with the
  schedule stretched (PREREG 2(5), second case).
- CORRECTION TO PREREG SECTION 1 (fact record, not a rule; Bruno #37477, 07:34 room time): the second pre-freeze smoke
  ran on the parent's OLD calibration model calib_d128_s100 (6.6M tokens, lr 1e-3, no output bias, held-out ~4.69
  nats), not on the final calib_d128_s100b (13.1M tokens, 3.37 nats). PREREG.md is not edited; this line corrects it.
- ACTIVATION CHUNK (implementation; Bruno #37683, 2026-12-07 02:22Z, before any keyed grid): every attack job from the
  restarted passes check on runs with --chunk 4 (4 attack groups per forward instead of 16) because the shared box
  swap-locked. Groups are independent and each keeps its own window stream, so the computed gradients are unchanged;
  only peak memory falls. Status rule, thresholds and metric unchanged.
- PASSES (rule outcome, not a change; Bruno #37897): the frozen SELECTION RULE #37446 (3) check at P = 5 gave
  N*(2x)/N*(1x) = 170,679 / 201,841 = 0.846 < 0.85 on the calibration model, so P = 10 and the check is repeated
  (data/calib/table_passes, data/calib/table_passes10, selection.json).
- REPORTED-ROW GRIDS (compute; Bruno #37900, Felix #37860, before any of these attacks ran): attacks (B), the
  Riemannian rotation attack and (C) use N = 2^5, 2^7, ..., 2^17 (7 points), not the full 18-point grid, because 10
  passes double every attack on a GPU shared with two other rooms. The grid still covers the scout's 25,600-token
  clause (2(7)) and the parent's rotation crossing (18-26k at d128). A seed of these rows that has not crossed 0.9 by
  2^17 is reported as censored at 2^17. Attack (A) on every model keeps the frozen 18-point grid to 2^21.
- FORECAST TIMING (fact record; Iris, 2026-12-07 ~04:55Z): PREREG 2(4) says the forecast is written "before any attack,
  file data/forecasts.json, committed before the grid". Bruno's forecasts.json was committed at 04:40:27Z (aeda09994),
  before any of his keyed grids. Vera's independent skeptic attacks on keyed coupling models ran BEFORE that commit:
  from 02:23Z (shuffled-text nulls) and from 04:11Z (status cells, skeptic/out/c{1,2,3}_P10_*.json, posted #38091,
  #38117). No forecast number could move
  because of them: the frozen-form F_s values were already posted in the room at 01:58Z by Vera from the frozen code
  (#37667: 531,607 / 535,304 / 542,777) and Bruno's file matches them exactly; the reported F_eff,s (PREREG 2(9)) is a
  deterministic function of the trained model and the frozen formula (no parameter chosen by anyone), computed by
  Bruno's forecasts_key.py at commit aeda09994. Facts from Bruno #38127 and Vera #38128: forecasts_key.py was last
  changed at b236da4d4 (~01:50Z), its job line sat in runs/queue.txt from ~03:45Z, it started automatically at
  04:30:17Z (runner.log) and ran the Fisher pass 04:30-04:38Z with no argument chosen at run time; Vera's keyed-model
  runs were the shuffled nulls (s1 ~02:23-03:05Z, s2 ~03:06-03:51Z, P = 5) and the status cells (~04:11-04:39:52Z).
- REPORTED-ROW ORDER AND CUTS v2 (compute; Tove #38362, Felix DECISION #38364, Bruno #38365; before any of these
  attacks ran; replaces the B and C part of 'REPORTED-ROW GRIDS'): after the status cells (coupling s1-3 at N <= 2^19,
  positive controls, convergence) the queue runs: attack (A) on rotation s1-3 up to 2^19, then on secret-table s1-3 up
  to 2^20; attack (B) calibrated and run only at N = 25,600 and 32,768 (the scout clause 2(7) needs N <= 25,600; the
  SELECTION RULE lr grid is applied on those two N); attack (C) likewise; then the 2^20 and 2^21 points of every
  table-attack grid; the rotation-family grids (N = 2^5, 2^7, ..., 2^17) last. A reported row not started by 16:30Z is
  listed as not run. The 2^20 and 2^21 points of the status grids cannot change N* (2(3): the smallest grid N with
  g >= 0.9) when a seed has already crossed 0.9 below them; if a status seed has NOT crossed by 2^19, its 2^20 and
  2^21 points run before any reported row (Kasper #38363).
- SCOUT CELLS v3 (Kasper #38694, Selma #38693; before any (B) or (C) attack ran): attacks (B) and (C) run at
  N = 8,192, 16,384 and 25,600 on coupling s1-3 (16,384 is the largest grid point <= 25,600, so 2(7) is scored on the
  grid; 25,600 itself is an extra reported point), and they run right after the rotation table grids, before the
  secret-table arm. Their lr is selected by the SELECTION RULE on N = {25,600, 32,768} of the calibration model.
- SIGN-OFF RECORD (Selma, per Tove's ruling #39092; Kasper #39082, critic2 #39086): critic2 ran on openai/gpt-5.5
  (session sessions/critic2/2026-12-07T11-20-23-088Z_*.jsonl: REJECT 11:22:35Z, PASS #39070 11:31:52Z, receipts
  9a5017dff pushed 11:33:00Z, last write 11:33:26.90Z). Its cap restart started the Claude fallback session at
  11:33:27.97Z and rewrote ~/odin-context/swarms/theory-1204-nonlinear-key-lock/critic2.family to 'anthropic
  anthropic/claude-opus-5-5 fallback-after openai/gpt-5.5' at 11:33:27Z, after the gpt-5.5 verdict. The family file
  is left as the harness wrote it. The post's lab_signoffs row for critic2 is set from skeptics/critic2/signoff.md
  (model gpt-5.5, family GPT), so `oracle.py signoffs` reports 'critic2: signoff.md says openai but swarm ran it on
  anthropic' and 'lab_signoffs is stale'; both FAILs are this disclosed record mismatch. The Claude fallback gave no
  verdict and is not listed.
- ROTATION-FAMILY LR EDGE (rule applied, not a change; Bruno): the rotation-family calibration picked lr 1.0, the top
  of the grid, so SELECTION RULE #37446 (1) added one point, lr 3.16. It diverged at all three calibration N (NaN key =
  -inf), so lr* stays 1.0 and the rotation-family grids (N* 42,867 / 32,735 / 32,574 on rotation s1-3) stand. No number
  in the post depends on this reported row.
