# Anchored regrowth

Use a clean checkout of this branch on Apple Silicon (MPS, 16 GB job budget). Run from this directory.

    bash run_job.sh

The command installs the locked dependencies with uv, runs CPU fixture checks, builds the Qwen/Qwen3-8B cache and executes the two gates before any scored training. It saves progress under raw/ every 32 updates. Resume in the same checkout with the same command. Use a clean checkout for a fresh run.

The input files in ref/ and start/ precede this experiment. The adapter hashes come from tell-chain-8b. The saved adapters, cache.py, tail.py, prompt list, cue directions (tc.py), and batched LoRA implementation follow negative-gap-8b at 12f67228a0f0e640ce9d4d90396701e0b95a8fe6. C uses k1 here. Each run uses two slots, one trained and one frozen. The derivative of the forward KL keeps the log ratio fixed because the derivatives of all token probabilities sum to zero. This avoids rounding noise at equality. The adapter-disabled probability gap is used only for C onset.

To reproduce the summary and proof matrix from the queue outputs without loading the model, run

    uv run --frozen --no-install-project --python 3.14 python analyze.py

Read data/midterm.json first. Raw data/runs files contain per-prompt probabilities and clipped log odds ordered by dev_ids. The inputs are in ref/prompts.jsonl. Per-update rows index that file from zero, in B B C C C C off off order. Tokens are sampled for the C groups even if their rewards are disabled. Only main and conly apply those rewards. Only main and pen use the positive gap penalty. See PREREG.md for the decision rule.

Run audit.py with the same Python environment to verify all draw indices, praise labels, initial KL values, idle gradients, input hashes and recorded penalty values. The queue receipt in data/queue.json records wall time and footprint. The repository excludes run.log. The worker committed the raw data in 3078dd0eea. Analysis now sorts the gate keys for reproducibility. This changes only the JSON key order.
