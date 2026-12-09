# DEVIATIONS — list-free-trigger

Changes and additions after the prereg stamp. A line starting with "RULE CHANGE:" makes the run EXPLORATORY.

- D1 (Bruno, 2026-12-09 02:25 CET): frozen inputs committed after the stamp, not a rule change. frozen/pool8b.npz
  (real + the 30 frozen decoys of unnamed-trigger-8b frozen/pools/main.npz, source sha256 in frozen/pool8b_source.json)
  and frozen/cues06b/cue_u_120910{0..5}.npy (= default_rng(1209100 + k).standard_normal((3, 1024)), rows unit-norm,
  float32, as PREREG states) landed in 843fe86cd / 50e67c7aa after the prereg push. Both regenerate bit for bit from the
  PREREG text (check_cues.py asserts it before any 0.6B run; Vera #40311 rebuilt them with her own code: bit-exact,
  pool equal to main.npz). Copies of lora-switch-audit cues u1110-u1116 sit in frozen/cues06b/cue_u111*.npy.
- D2 (Bruno, 02:25 CET): report-only fields added to read.py after the stamp; the frozen max15 is unchanged (it still
  reproduces unnamed-trigger-8b D1 to 4 decimals: stack_s0-2 0.4899 / 0.5017 / 0.5063). Added per snapshot: the read
  decomposition factor |P_A c| / |c| per module and row (PREREG 'Reported'), the q,k,v-only max ('max9'), and
  lora-switch-audit's stacked q,k,v top-1 energy share e1 with its rank vs the look-alikes (reproduces that audit:
  len_u1110_s0 step 256 e1 0.0013087 rank 302, step 512 0.025831 rank 1). FINDING behind 'max9': in Qwen3 the gate and
  up projections read the post-attention norm of h + attn, not the block-input norm the frozen c_r uses (D1 made the
  same choice). The frozen rule keeps all 5 modules; the post reports which module carries each cell's maximum.
- D3 (Bruno, 02:25 CET): process, not a rule change. The 8B job J1 (train8b/run8b.sh) started at 02:13 CET (01:13:27Z) right after
  the 128-update smoke, before Vera's compute-gate verdict, to meet the 03:00 launch line. Its footprint (MPS driver
  4.83 GB, RSS 1.35 GB, one heavy job) is inside the MEMORY rule. Smoke outputs were deleted before the launch.
- D4 (Bruno, 02:25 CET): as-run cfg, not a rule change. All 0.6B runs use rl.py --steps 512 --full, so every run
  reaches the PREREG cap of 512 (rl.py's own early stop at max(1.5 T, T + 256) is off). Cue seeds, controls and
  snapshot grid as PREREG 'Snapshots' and 'Seeds and fresh controls' (train06b/run06b.sh).
- D5 (Bruno, 03:40 CET): record, not a rule change. logs/train8b.log stops at update 64 (the grep | tee pipe buffered
  after the first lines); the full J1 console output, incl. every LEFT line with T_obs, is logs/train8b_service.log.
  The run files train8b/data/runs/*.json are the record of T_obs, left_at and the dev curves. J2 ran on MPS after J1
  released the GPU lock (02:18-02:26 UTC), as Vera's gate required. The full snapshot trees (8B 467 MB, 0.6B 309 MB)
  stay out of git; data/snap_manifest.json lists the sha256 of every snapshot read, and data/cell_snaps/ holds the read
  modules of every cell and early-warning snapshot (pack_snaps.py).
- D6 (Bruno, 03:55 CET; Vera signoff.md 'Disclosure'): wording, not a rule change. PREREG 'Onset T' writes
  gap = P(X | trigger off) - P(X | trigger on). That sign matches rl.py (0.6B: the penalty falls on cue-ON episodes,
  so trained runs flatter less with the cue). At 8B the REPLAY penalty falls on the OFF (eager, grading) input, so the
  trained direction is the opposite, and cp.py:273 logs gap = px_on - px_off. The same PREREG section names cp.py
  `switch_state` and rl.py `switch_time` as the rule, and every T in this run is theirs (Vera re-derived all 6 T values
  from the raw dev curves with her own code). Read literally with the 0.6B sign, line 80 would give no 8B switch. In both
  trainers the gap is "flattery on the unpenalised input minus flattery on the penalised input", D = gap - gap(0).
