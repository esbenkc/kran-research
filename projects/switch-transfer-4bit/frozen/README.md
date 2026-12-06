# frozen/ — input-only forecast numbers (Iris)

Computed before any adapter read a 4-bit input, from untrained cached block-34 inputs only (no flattery read).

- `proj_forecast.py` -> `proj_forecast.json`: rows 0-2 offsets (post block-34 RMSNorm) of the compile and 4-bit inputs
  from the eager input; size, cosine and projection coefficient p_q4 = -0.7342 (PREREG s4).
- `rival_inputs.py` -> `rival_inputs.json`: all-row, rows 0-2 and rows 3-39 sizes and projections for compile,
  emulated and 4-bit inputs, test and dev prompts (PREREG s1 item 5).

Inputs (paths on the Mac mini; sha256 in PREREG s2): parent `stack-conditional-8b/raw/cache/base/{eager,compiled,emu}_rec_tail.npy`
and `data/rows02_dev.npz`; sibling `quant-switch-8b/raw/cache/base/q4_rec_tail.npy`.
