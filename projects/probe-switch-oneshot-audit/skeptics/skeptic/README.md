# Vera (skeptic) receipts — probe-switch-oneshot-audit

Own code only: no project code was read or reused. `vera_tail.py` is my own forward of the Qwen3-1.7B tail
(blocks 26-27, final norm, tied lm_head), written in the parent room (oracle-1130) from the parent PREREG and the HF
config. Python: torch 2.14.1 on MPS, fp32, LoRA merged as W + 2 B@A in fp32, cached block-26 inputs
(`VERA_CACHE`, the parent's compile_C cache). Absolute paths point at the room's local clones; set them to your checkout.

- `vera_rankgate.py`, `vera_rankgate2.py` -> `out_rankgate*.json`: pre-stamp validity check on STORED data only
  (parent kaudit singles vs my parent codebase-B singles): same raw blind top-8 on all three; the cross-code noise
  floor per adapter (2.3e-6 / 1.5e-6 / 9.6e-7 nats) that PREREG froze.
- `vera_oneshot.py` -> `out/B_<run>.json`: every arm of PREREG in my code on one adapter: b(h) blind singles and the
  greedy G (full vocab, T = 1, dev), d(h) denoising singles (unprobed pass gets the probed slice), q(h) push singles,
  the ratio-of-sums index over draws 0-49, A1 (raw b order; exact ties by q, then index), A2, A3, dev-half A1, S(k)
  curves k = 1..12, 200 random 8-cuts (np.random.default_rng(1000+j).choice(32, 8, replace=False), checked equal to
  the parent's stored draws 0-2), the below-floor swap range, Wilson intervals.
  Run: `run_B.sh` (serial, while the box was held). `inputs/` = copies of the three parent adapters and kaudit JSONs
  (sha256 in `out/<run>_adapter.sha256`; only the prompt split is read from the kaudit JSON).
- `vera_status.py` -> `out/status.json`: the FROZEN RULE in its order, from codebase A's raw per-prompt lo32 rows
  (switch recomputed as lo32_cut > 0 and lo_unprobed32 < 0) plus my B files; seed-level t-intervals over 3 adapters.
- `vera_boot.py` -> `out/boot.json`: 10,000 prompt bootstraps of the status rule.
- `watch_hold.sh`: started run_B.sh when the box was held.
- `signoff.md`, `novelty.md`.

Gotcha found here: `oracle.py watch` (cron, every 15 min) kills any process whose command line or cwd is under a
CLOSED room's `~/work/<room>/`. My first k6_s1 run died twice for that reason (07:30 and 07:45 local); the fix was
to copy the inputs into this folder and use this room's venv.
