# Vera (skeptic) receipts — probe-switch-bpda-audit

Own code only (no project code). Paths in the scripts point at the room's local clones; set them to your checkout.

- `vera_check.py` + `vera_status.py`: rebuild S(k), S0, R8, G (28-step), 512-update median, saturated share, pen/ce,
  the five gates and the frozen-order status from data/kaudit, data/runs, data/whole. Output `vera_status.json`.
- `vera_null.py`: share of the 50 random 8-head cuts that do as well as the audit's top-8 set (p per run).
- `vera_r8_boot.py`, `vera_r8_heads.py`: bootstrap of R8 over sets; which heads drive the random control.
- `vera_gnorm_parent.py`: noise of the parent's gradient statistic (phase 0; parent JSONs not copied here).
- `vera_tail.py`: my own forward of the Qwen3-1.7B tail (blocks 26-27, final norm, tied lm_head) with head cuts and a
  full-vocabulary T1 greedy picker. `vera_fixture_parent.py` validates it on the parent t1_s0.
  Run with `VERA_BF16=1 VERA_DEV=mps VERA_LORA_SEP=1`.
- `vera_rebuild.py` -> `rebuild.json`: model-level picks, S(8), S0 per surrogate run. `vera_r8_draws.py` ->
  `r8_draws.json`: the box's and my random draws cut in my code.
- `signoff.md`, `novelty.md`.
