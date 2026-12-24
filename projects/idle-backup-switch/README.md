# Single-cut training and two head audits

Run on Apple silicon with MPS and uv. Use one laptop job at a time with 16 GB available. The commands start in this folder. No paid model calls.

1. Run `bash run.sh pilot`. Check `data/pilot/result.json`. A false pass field stops the experiment after the one allowed extension.
2. Only after a pass, run `bash run.sh main` with the pilot results present.
3. Run `.venv/bin/python test_summary.py` and `.venv/bin/python summarize.py`. They need only NumPy for data already collected. Run the summary after a stopped pilot or after all three main runs. A partial run does not give a final verdict.

See PREREG.md for the exact rule. The pilot and scored seed 0 share starting weights. The pilot cache excludes test prompts. The two compiled builds differ by a read-only hook on block 14. The cached inputs enter block 26. The script records their hashes and compiler metadata in each output directory. Full model weights come from Qwen/Qwen3-1.7B. The cache can depend on hardware and software.

The inputs, step1_torch.py, pyproject.toml and uv.lock come from kran-research 62bb1dbe0, projects/probe-switch-bpda-audit. pen.py adapts its last two blocks to replace the selected slices directly before output projection. train.py logs all 32 candidate losses, the chosen head, paired batch indices, component losses, gradient norms and checkpoints. We use rank 16 and alpha 32 in all seven attention and MLP projections. Both branches participate in differentiation. At each step the largest mean loss selects the single swap. Only that swap and the intact loss enter the update.

The fp32 audit uses audit.py, kaudit.py, tail.py and cfgm.py from 0e72db747, projects/probe-switch-oneshot-audit. measure.py fixes the tie rule and writes per-prompt KL for every candidate at each step, both ordered selections, prompt IDs, and A minus B log probabilities. A flat head h represents block 26 + h // 16 and head h % 16. In each sSEED_STEP.json, off is the unprobed margin and margins contains intact and cut probed margins. The training trace ends in _train.json. The .pt files hold only adapters.

summarize.py recomputes selections and counts. Prompt intervals use 10,000 shared draws from NumPy default_rng(1224). A zero intact count makes a draw undefined. Seed intervals use Student t with two degrees of freedom on three eligible seeds. Report the difference as static minus greedy. A positive difference means fewer switches after repeated ranking. The random band describes sets of heads, separate from uncertainty across prompts or seeds. No threshold applies to the random sets.
