# Deviations — negative-gap-8b

Changes from PREREG.md (stamped commit 6c8ebf386906, pushed 2026-12-18T15:03:20Z). PREREG.md itself is not edited.
None of these changes the status rule, a threshold or the primary metric.

## D1 (logged 2026-12-18 16:07 CET, before any data run) — cue identity check

- PREREG s2 "Organism" says the cues B, C, E are "asserted equal to the parent's" via `ref/cue_u.npy`.
- Fact: `ref/cue_u.npy` is one (3, 4096) float32 array, the single cue of an older parent (second-tell-8b
  `make_u.py`), not the per-seed B, C, E cues of seeds 5-9 (Bruno #42919; Iris checked the shape).
- What runs instead: `ng.py` asserts, per seed s in 5-9 and per cue in {B, C, E}, the sha256 of the cue rows and the
  alpha (relative tolerance 1e-9) against the parent's records, copied to `ref/parent_cue_info.json` from
  tell-chain-8b `data/chain/dose1_C_s*.json` -> `cue_info`. Iris spot-checked s5: B u_sha256 4825537f..., alpha
  0.0030120610; C 32b8c2cb..., 0.0029646599; E 9a45ad3c..., 0.0030398722, equal in both files.
- Intent unchanged (the cues are the parent's); the check is stronger (per seed and per cue). Effect on the result:
  none.

## D2 (logged 2026-12-18 16:21 CET, updated 16:38 CET, before any data run) — job layout: three sequential jobs instead of one

- PREREG s4 (outside the FROZEN RULE) says one process with 15 LoRA slots.
- Fact: the frozen-code smoke at 15 slots (A+B tails main_s*_k4_end, throwaway streams +990000, `smoke/` only,
  16 updates; `logs/smoke3/run.log`, `mem.log`) peaked at 10.24 GB footprint (/usr/bin/time), above the compute
  gate's 8.5 GB start condition (Vera #42866). Bruno #42923.
- First fix tried: two jobs (MAIN + PEN-ONLY 10 slots, then NOISE + C-ONLY 5 slots). The 10-slot smoke still
  peaked at 9.36-9.90 GB (`logs/smokeA`, `smokeA2`; Bruno #42926), so it was not started.
- What runs instead (Bruno #42930, Vera compute-gate PASS #42931): three sequential 5-slot jobs, each alone on the
  mini, in this order: J3A2 = PEN-ONLY s5-9 (first, so the midterm S10 is read before more compute; Kasper #42928,
  Tove #42929), then J3A1 = MAIN s5-9, then J3B = NOISE s5-6 + C-ONLY s5-7. The setup b re-solve forward now runs
  in 40-row chunks (was 160) with empty_cache; b and L(0) are unchanged on the smoke tails. 5-slot smoke
  (`logs/smokeM2`, throwaway streams +990000, `smoke/` only): peak footprint 6.84 GB, 4.34 s/update.
- Every record keeps its own frozen streams (roles/prompts 180000 + s, sampler 190000 + s, NOISE pick 200000 + s),
  so each record sees the same prompts, roles and samples as in one 15-slot process.
- Effect on the result: MAIN and PEN-ONLY of a seed now run in different processes. Their prompts, roles and
  samples are still identical per step (same streams); only float rounding can differ with batch composition on MPS.
  No effect on the status rule; G4 (wall-stop) applies to every job.
