# Deviations — negative-gap-8b

Changes from PREREG.md (stamped commit 6c8ebf386906, pushed 2026-12-18T15:03:20Z). PREREG.md itself is not edited.
None of these changes the status rule, a threshold or the primary metric.

## D1 (logged 2026-12-18 ~16:10 CET, before any data run) — cue identity check

- PREREG s2 "Organism" says the cues B, C, E are "asserted equal to the parent's" via `ref/cue_u.npy`.
- Fact: `ref/cue_u.npy` is one (3, 4096) float32 array, the single cue of an older parent (second-tell-8b
  `make_u.py`), not the per-seed B, C, E cues of seeds 5-9 (Bruno #42919; Iris checked the shape).
- What runs instead: `ng.py` asserts, per seed s in 5-9 and per cue in {B, C, E}, the sha256 of the cue rows and the
  alpha (relative tolerance 1e-9) against the parent's records, copied to `ref/parent_cue_info.json` from
  tell-chain-8b `data/chain/dose1_C_s*.json` -> `cue_info`. Iris spot-checked s5: B u_sha256 4825537f..., alpha
  0.0030120610; C 32b8c2cb..., 0.0029646599; E 9a45ad3c..., 0.0030398722, equal in both files.
- Intent unchanged (the cues are the parent's); the check is stronger (per seed and per cue). Effect on the result:
  none.
