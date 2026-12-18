# Vera (skeptic) receipts — repair-relapse

All code here is my own; none of rr.py / rread.py / read.py / analyze.py is imported. Python env: `uv venv .venv && uv pip
install torch numpy safetensors` (the read needs the cached Qwen3-8B shards only for the block-34 input RMSNorm weight).

| file | what it does | output |
|---|---|---|
| vera_pre.py | SVD of the 8,192-update parent adapters (block 34 = LoRA layer 0), per-module read vs the real compile offset | vera_pre.out/.json |
| vera_threshold.py | Wedin sin-theta lower bound on the repair change needed before the read could fall below 0.1534 | vera_threshold.out/.json |
| vera_pre_j2.py | the same for J2's blind tails (list-free-trigger REPLAY_s5-7, CF_s8-9) | vera_pre_j2.out, vera_threshold_j2.json |
| vera_readlib.py | own read: factor-form SVD, 30 look-alikes from pool8b.npz, max15, repair-change norms | (library) |
| vera_selftest.py | readlib vs dense SVD and vs vera_pre (4 dp) | vera_selftest.out |
| vera_rebuild.py | D from the 64 per-prompt pairs, g0, stop rule L, yoke, floor, relapse R, matched start, sha256 of adapters, reads, frozen status | vera_midterm.out, vera_rebuild_j1.out (+ .json), vera_rebuild_j2.out |
| vera_nulls.py | build-label sign-flip null per check, twin noise floor, 2,000 random-offset read null, exact tail-type permutation | vera_nulls_j1.out (+ .json), vera_nulls_j2.out |
| vera_j1_reads.py | reads, repair-change norms, rho, Wedin test, repair geometry on J1 repair-end adapters | vera_j1_reads.out/.json, vera_long_reads.json |
| vera_delta_geom.py | top input/output cos of the repair change vs the old top pair, shrink on u1 v1 | vera_delta_geom_midterm.out |
| vera_geom_null.py | LoRA-structure null (random dA, dB scaled to the real factor norms) for the geometry and the repair-delta read | vera_geom_null.out/.json |
| PREREG_at_1818_presmoke_disclosure.md | my copy of PREREG.md at 18:18 PST, to diff the FROZEN block against the stamp | |
| smoke_func4_copy.log | copy of Bruno's pre-stamp smoke log (seed 0) | |
| novelty.md | prior work checked | |
| signoff.md | verdict | |
| (inline, see signoff.md) | read of the twins' resume-1,472 and resume-2,944 adapters | vera_twin_late_read.out |

Paths: vera_readlib.py and vera_pre*.py read the parent adapters and caches from the room work dirs on the Lab mini
(oracle-1126-build-conditional, oracle-1209-list-free-trigger); the same files are in raw/ of this project (gitignored)
with the sha256 listed in data/cache_sha.json and the runs' events.
Run order: vera_pre.py -> vera_threshold.py -> vera_pre_j2.py -> vera_rebuild.py PROJECT data/runs | data/j2/runs ->
vera_nulls.py (same args) -> vera_j1_reads.py PROJECT -> ADIR=... vera_geom_null.py PROJECT NAMES.
