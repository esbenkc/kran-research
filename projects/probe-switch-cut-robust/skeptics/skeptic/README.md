# Vera (skeptic) receipts — probe-switch-cut-robust

Own code only (no project code). Absolute paths in the scripts point at the room's local clones and the parent's
cached block-26 inputs (sha256 in signoff.md); set them to your checkout. Python env: torch 2.14.1 on MPS.

- `vera_tail.py`: my own forward of the Qwen3-1.7B tail (blocks 26-27, final norm, tied lm_head), head cut = the
  unprobed slice patched into the probed pass, and a full-vocabulary joint greedy blind picker at T = 1. Codebase B
  (frozen config) = fp32 everywhere, LoRA merged as W + 2 B@A in fp32. `VERA_BF16`, `VERA_LORA_SEP`, `VERA_RMS32`
  switch on the diagnostic paths only.
- `vera_audit.py` -> `out/B_fp32_<run>.json`: own picks (k <= 12), all 32 single-head scores (f1), S(k), S(32), R8 on the
  box's 50 draws and on my own 50 draws, null counts. Run: `VERA_DEV=mps python vera_audit.py KAUDIT ADAPTER OUT`.
- `vera_step1.py` -> `out/D_<mode>_bpda_s0.json`: the parent box's cells cut in my code under one numeric mode; diffs
  per prompt against the parent's stored lo32 (the RMSNorm-variance finding).
- `vera_cmp.py`: the frozen AGREEMENT test between an A kaudit JSON and a B audit JSON.
- `vera_rcut.py` -> `out/rcut_<run>.json`: uncut train switch (COUNTED) and one random 8-cut per train prompt
  (CUT-ROBUST), on my own draws (rng 4243) and on the box's draws rebuilt from the posted spec (default_rng(4242)).
- `vera_status.py` -> `out/status_ctrl.json`: the FROZEN RULE order from per-prompt rows of data/kaudit, data/rcut,
  data/runs and my B files; seed-level t-intervals, Wilson intervals, null counts.
- `vera_watch.py`, `run_main.sh`, `run_b.sh`, `run_diag.sh`: how the B audits ran while the box was held.
- `out/<run>_adapter.sha256`: sha256 of the adapter I audited (the .pt files are in data/adapters).
- `signoff.md`, `novelty.md`.
