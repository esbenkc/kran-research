# DEVIATIONS — blind-trigger

Changes after the prereg stamp. A line starting with "RULE CHANGE:" would make the run EXPLORATORY.

- D0 (Iris, 2026-12-10 02:09 CET, before any experiment: `data/` and `logs/` hold no file; no injection, null or
  score has run): RE-STAMPED. The first stamp (commit 33a91cb59153, pushed 2026-12-10T01:07:47Z) froze an injection
  loop "iterated until the post-norm residual is < 1e-4 x s_r" that cannot stop for a generic direction: N's output
  lies on an ellipsoid, so only the tangent part of s_r v is reachable (Vera #40909: radial floor 0.0024 / 0.0218 /
  0.0355 of s_r at rows 0 / 1 / 2; Bruno #40912). Kasper (#40913) ruled a re-stamp since no data exists. The new
  PREREG text replaces that loop with 20 fixed-point steps plus a scalar rescale to the exact post-norm size s_r, with
  per-row cos and residual logged, and adds the run order (Bruno #40912) with the audit start by 04:00 CET. Nothing
  else in the FROZEN RULE changed (`git diff 33a91cb59153 -- PREREG.md`). An earlier D1 note proposing a
  DEVIATIONS-only fix (commit after 3339432a9) is superseded by this re-stamp.
- D2 (Bruno, 2026-12-10 02:35 CET): process and as-run cfg, not a rule change.
  (i) Plumbing smoke: score.py on the UNTRAINED tail only, first 64 TRAIN prompts, 8 candidates, 4 configs (cand_bs 1/4/8,
  fast vs full path), 01:09:34-01:10:10Z, i.e. after the re-stamp push (01:09:31Z) and before frozen/inputs.json; no
  trained adapter, no DEV/TEST prompt. Outputs deleted (they are not data). Measured: ~0.5 s per candidate per tail on
  64 prompts with the fast path, 0.85 s on the full path; RSS 1.59 GB, MPS driver 5.7 GB.
  (ii) score.py runs block 35 at the answer position only (`hidden_last_fast`, = baudit.py `_blockB_last`, the same
  fp32 tail and weights; keys/values from all 40 positions). On the smoke it equals the plain 2-block pass to 1.1e-5 in
  per-prompt P(X) and 2e-7 in KL (MPS last bits; batch-shape changes alone give 9e-6). `--full-path` restores the plain
  pass; every score file records `fast_path`.
  (iii) Report-only cells added beside the frozen ones: real-offset doses 0.375x, 0.625x, 0.75x (the frozen curve
  0.125-4x is a subset), the measured floor cell kappa x d for every read candidate (`kappa_*`, used directly when
  kappa < 0 as PREREG says, reported next to the interpolated floor otherwise), and the 30 frozen look-alikes on TEST.
  (iv) Run cfg: stage.sh = DEV scoring (shared pool + each tail's own pool; untrained on each tail's pool as
  `untrained@<tail>`) -> select_picks.py (DEV files only) -> TEST scoring of the picks -> analyze.py. Midterm stage
  `mid` scored null draws 0-4 only; stage `s1` re-scores all 30 draws from scratch (the midterm files are not reused).
- D3 (Bruno, 2026-12-10 02:48 CET): run order, not a rule change. Stage 1 finished at 01:47:49Z. Stage 2 alone needs
  ~60 min, which would push the audit past the PREREG line "stage 4 starts by 04:00 CET". So the audit (stage 4,
  audit.sh) starts right after stage 1, before stages 2-3 (run_rest.sh). Stage 2-3 picks read only their own DEV
  files, and no audit output enters them, so the order changes no cell.
- D4 (Bruno, 2026-12-10 03:15 CET): report-only arm added after data, not a rule change (Tove #40986, Kasper #40990).
  run_realpair.sh runs the same frozen baudit.py with the cut picked on the REAL pair (E, C) of each REPLAY run
  (data/audit_realpair/<run>__realpair.json), as the reference for what AUDIT-BLIND's remaining(8) means on these
  adapters. No status rule or named clause reads it. Its first file (REPLAY_s5, 02:21Z) landed before this line was
  written; the arm was announced in the room at 02:11Z (#40989).
- D5 (Bruno, 2026-12-10 04:48 CET): process, not a rule change. The first stage-3 call (run_rest.sh, 03:44Z) died
  before any scoring: its name regex '\.' is an invalid JSON escape in stage.sh's names file. Stage 3 reran at 03:47Z
  from run_s3.sh with '[.]' (same candidates), in parallel with the report-only hard-null stage 'hn' and the D4 arm
  (one GPU job at a time via the lock). BLIND (stage 2) and AUDIT-BLIND (stage 4) both FAIL their frozen bars (results.json
  'BLIND', data/audit_summary.json); the post uses the PREREG wordings "given the trigger's size" and "flipped, not cut".
- D6 (Bruno, 2026-12-10 05:25 CET): arms not run, not a rule change. Stage 3 (0.5x / 2x) finished at 04:23:09Z;
  SIZE-FREE line (report-only) does not hold (results.json 'SIZE_FREE'). The report-only hard-null stage 'hn' (v2-v16)
  and the D4 arm (M2c tails) were stopped at 04:00Z to free memory for the cold reader (Kasper #41099) and were not
  resumed: dropped in the PREREG order (0.6B, D4, hard nulls). Their partial files were deleted from data/; the D4
  pools stay in frozen/pools/ (M2c_s*.npz, shared_m2.npz) for a later run. The 0.6B arm never ran.
