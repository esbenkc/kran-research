# Vera (skeptic) receipts — alarm-line-4bit-8b

Run from the room work dir (`/Users/esben/work/oracle-1219-monitor-drift-law`), paths are relative to it; the scripts
read `kran-research/projects/alarm-line-4bit-8b/data/` and the parent branch `origin/swarm/oracle-1118-panel-fine-tune-8b`.
`uv run --with numpy --with scipy --with scikit-learn python <script>`; the MLX forward also needs `--with mlx-lm --with transformers`.

- `vera_common.py`, `vera_rebuild_lib.py`: my probe scoring, lines, rates, offsets (no teammate code).
- `vera_parent_lines.py` (pre-stamp): per-probe bf16 lines and the Gaussian-tail misfit.
- `vera_rule_sim.py`, `vera_rule_sim2.py` (pre-stamp): null-world simulation of the frozen rule (PREREG s5).
- `vera_midterm.py`: midterm (a) from raw cty_bf16.npy.
- `vera_forecast.py kernel q4` / `q8 q3`: the frozen forecast rebuilt (offsets.npy outputs not committed: 2 MB each).
- `vera_rebuild.py BUILD`: clauses A and B, status, nulls, in-domain offset, per probe.
- `vera_contraction.py q4`: A_meas, true/false shifts, gap, slope, city bootstrap.
- `vera_clauseA_power.py`: clause-A power at the measured drift size.
- `vera_mlx_forward.py OUT.npz 150 96` + `vera_mlx_compare.py OUT.npz 96`: independent Qwen3-8B forward in MLX with real
  4-bit kernels (output npz, 196 MB, not committed).
- `signoff.md`, `novelty.md`.
