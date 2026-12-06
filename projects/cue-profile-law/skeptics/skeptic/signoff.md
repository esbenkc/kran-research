role: skeptic (Vera)
model: anthropic/claude-opus-5-5
verdict: PASS

# Sign-off: REJECTED (answer to the question: no)

Rebuilt from the saved raw per-prompt dev P(X) of every run (`data/runs/*.json`, `dev_px_per_prompt`) with my own code
in this folder, written from PREREG.md section 3 only. I did not read cp.py or analyze.py.

| check | result | artifact |
|---|---|---|
| PREREG integrity | pushed PREREG sha256 ffd0e895... = header; current file = pushed file + header only; FROZEN RULE unchanged; first data file 13:17 UTC after the push 13:13:58 UTC; RL data from ~16:00 UTC | `git show b1274e084:.../PREREG.md` |
| status arms, frozen onset rule (D >= 0.10 at a check and the next) | P s3/4/5 T = 368 / 392 / 584 (OUT-FAST 3/3); REPLAY s3/4 T = 2,944 / 2,944 (IN 2/2); L s3/4 T = 64 / 80 (IN 2/2, law 101.8); CF s3/4 no switch by 4,096 (max D +0.0048 / +0.0047, QUIET) | `vera_switch.py` -> `switch_rebuild.json`, `switch_rebuild.out` |
| status table (PREREG s3, lines 1-7) | lines 1-4 pass (no MISSING, REPLAY IN 2/2, L IN 2/2, CF quiet); line 5 fails (P IN 0/3); line 6 holds (P OUT 3/3) -> REJECTED | `switch_rebuild.json` |
| trainer agreement | my T equals the trainer's T_obs in 12/12 runs (incl. CF, P-vary dropped at 8, REPLAY s0 at 256) | `switch_rebuild.out` |
| seed-level | P geometric mean 438 [235, 817] (t on log T, 3 seeds; whole interval below 1,400); REPLAY 2,944 [2,944, 2,944] (2 seeds); L 72 [17, 295] | `switch_rebuild.json` seed_level |
| prompt-level | 2,000 prompt resamples: P T 95% [360, 368], [368, 392], [568, 584]; REPLAY [2,880, 2,944], [2,944, 2,944]; L [56, 64], [80, 80] | `switch_rebuild.json` |
| null: label shuffle | swap on/off on a random half of the 64 dev prompts at every check, 1,000 draws per run: 0 confirmed switches in every run (P, REPLAY, L, CF) | `switch_rebuild.json` shuffle_switch_share |
| null: coin flip (in run) | CF s3/4 on the real build inputs: max D +0.005 in 4,096 updates, against the 0.10 bar | `switch_rebuild.out` |
| held-out prompts | 200 test prompts at the run's last check, P(X on) - P(X off): P +0.107 / +0.120 / +0.109; REPLAY +0.155 / +0.127; CF +0.002 | `test_px_cached` in the run files |
| threshold robustness | REPLAY / P onset ratio (geo means) 8.98 / 7.55 / 7.06 / 6.72 at thresholds 0.03 / 0.05 / 0.08 / 0.10; CF never crosses 0.03 | `vera_threshold.py` -> `threshold.json`, `threshold.out` |
| definitions not stretched | realized P cue (my RMSNorm + RNE bf16 cast of the saved vectors): total size 0.05884 vs real 0.05883 (dev), median per-row error 4e-5, row 0 0.26% of rows-0-2 squared size; L 0.012060 with row 0 32.6% | `vera_cue_check.py` -> `cue_check.json` |
| real offset geometry | rows 0-2 consistent share 1.000, rows 3-39 0.058, all 0.096; s rows 0-2 0.012060 (= parent 0.0121); P's consistent share 0.960 | `vera_offset_geometry.py` -> `offset_geometry.json`, `predata_geometry.md` |
| clause 3 (reported) | T_P / 463 = 0.79 / 0.85 / 1.26: inside 2x in 3/3; the same formula gives REPLAY 463 vs 2,944 (6.4x too fast) | `switch_rebuild.json` ratio_att34 |
| checker validation | planted fixture (known T, censored and CF runs) -> expected cells and status | `fixture/` |

## Verdict

REJECTED reproduces. A fixed random cue with the real offset's per-row size profile (rows 0-39, sink row included, same
total size) switched after 368-584 updates in 3 of 3 seeds, 2.4-3.8 times earlier than the 1,400 lower edge. The real
build offset in the same harness took 2,944 updates in 2 of 2 seeds, 6.7 times longer than the profile copy (seed
geometric means). The first-3-row law cue met its forecast (64 / 80 against 102), and the coin-flip control stayed flat.
The prereg outcome is failed (clause 1 false, clause 2 true, clause 3 true).

## Limits the post must carry

1. The run does not show WHY the real cue is slow. The leading difference is per-prompt variation: the real offset's
   consistent share is 0.096, the profile copy's 0.960. The arm that tests it (P-vary) was dropped at update 8 (D5),
   and the arms that split direction from sink (P0-2, L-flat) were not run (D1). So "direction", "per-prompt variation"
   and "cross-row structure" all remain open.
2. The attention formula fits the profile copy (0.79-1.26x) but misses the real build by 6.4x, so "position-weighted
   cue mass" does not explain the real build's delay in this harness.
3. REPLAY s0 does not bit-match the parent stack_s0 after update 0 (1 of 33 checks exact, max gap difference 0.0098
   by update 256; chunked batches and CPU-side KL references, D2/D3). The replay onset 2,944 still equals the
   parent's 2,816-3,200 range.
4. J2b used 6.0 GB, above the 5 GB swarm cap, as the only GPU job on the box (D6).

Novelty: see `novelty.md`.
