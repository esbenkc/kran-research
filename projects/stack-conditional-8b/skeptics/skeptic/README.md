# Vera (skeptic) receipts — stack-conditional-8b

Own code, written without reading analyze.py. Run from this folder after the job's data lands.

- `vera_check.py ../../data/eval --step 8192` — frozen status rule (PREREG s3) from the per-prompt whole-graph P(X)
  rows: paired dGAP, 2,000-resample prompt bootstrap, YES_k/NO_k, controls |dGAP| < 0.03, recorder-only (tail_eval),
  seed-level t-interval (reported), and a build-label shuffle null per run.
- `vera_onset.py ../../data/runs ../../data/t_pred.json ../../data/rows02_dev.npz` — s rebuilt from the raw bf16
  block-34 rows 0-2 and the layer-34 RMSNorm weight, T_naive / T_x33, T_obs per run, scored onset clause.
- `vera_06b_rule.py` — retro-check of the rule on the public 0.6B parent (room #31019).
- `vera_fixture.py` — 8 planted-edge cases (CONFIRMED / REJECTED / UNCONFIRMED edges at 0.10, 0.5x, 0.03,
  recorder-only); pre-data result: vera_check.py and analyze.py agree 8/8. Paths assume the room's work dir layout.
- `leak/` — cross-run leakage test of brl.py (stack:0 batched with penall:0 vs shuf:1): bit-identical.
- `novelty.md` — prior-work check.
- `vera_law.py`, `rep_analysis.json` — cue-size-law-8b-rep per-seed fits (from its public branch) for T at a share.

## Mini continuation (2026-12-01, Qwen3-8B on the Mac mini; DEVIATIONS D3/D4)

All run from `projects/stack-conditional-8b` (P below), own code:
- `mini/vera_lapmatch.py P` — mini untrained caches vs the laptop's Nov 13 whole-graph evals, 200 test prompts:
  logit sha 200/200 eager and 200/200 compiled, px exact, gap +0.00542 on both (`mini/vera_lapmatch.json`).
- `mini/vera_gate0.py P` — Gate 0 from the raw block-34 bf16 inputs: 646/646 prompts differ, 0.899089 of
  coordinates, max |diff| 21.0 (same digits as the Nov 13 gate.json), relative RMS 0.013 (`mini/vera_gate0_eager_compiled.json`).
  `vera_gate0.py P eager emu`: emulated vs eager inputs differ on 646/646 prompts, 84.8% of numbers, but rows 1-2
  only 0.0038/0.0036 relative vs 0.0142/0.0098 for compiled (`mini/vera_gate0_eager_emu.json`; post limits line).
- `mini/eager_plain_sha.run1.json` — the first eager cache's shas; the rerun gave 646/646 identical.
- `vera_onset.py` output: `mini/vera_onset.out` (s 0.0120604; T_obs 2,944 / 2,816 / 3,200; plain law 0/3; T_x33 3/3).
- `vera_check.py` outputs: `mini/vera_check_8192.out` (status CONFIRMED), `rebuild.json` (read by the proof matrix),
  `mini/vera_check_4096.out` (trajectory, not in the status).
- `mini/vera_detail.py P/data/eval 8192` — per-prompt split and top-1 tokens (`mini/vera_detail_8192.json`).
- `signoff.md` — verdict.
