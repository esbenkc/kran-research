# Frozen attention projections

Use a clean checkout on Apple silicon with Metal and uv. The scripts pin MLX 0.33.0 and NumPy 2.5.5 on Python 3.12. From this directory run

```sh
uv run --script score.py midterm
```

This rebuilds the decision from the saved rows. For new training use a separate empty directory containing copies of tasks.py, run.py and score.py. Existing fits are reused by file name. Do not mix runs from different versions.

```sh
uv run --script run.py midterm
uv run --script score.py midterm
```

Only after a passing gate and review would the corresponding two commands with `final` run the remaining 60 fits and score all 72 together.

## Reading the records

Each position has one symbol and an optional second symbol. A −1 in the second column contributes zero. The alphabets start at 0, 16 and 32. A record sums its two embeddings at the same position. Symbol 48 asks for a copy or sum. Symbols 49 and 50 ask for ranks one and two. For lookup the last symbol is the query. Targets and predictions are zero-based within the output alphabet. All tasks use 16 logits. Adjacent lookup rows 2i and 2i+1 exchange partners. Accuracy counts individual rows. The prompt interval samples pairs together.

Training alternates lengths starting with n=4. Each fit resets MLX and NumPy to the training seed. Each task resets its test generator to 12345. The bootstrap generator starts at 54321. The optimizer uses the MLX AdamW defaults including no bias correction. The original and final parameter digests identify unchanged weights. The batch digest covers the training inputs and labels in order. Losses are from selected training batches before the corresponding update. Only the last model supplies predictions. Timing and peak device allocation are runtime diagnostics and can vary.

## Outcome

The midterm stopped the run. Four fully trained models exceeded 95%. Induction and two-hop lookup fell short. The 24-cell forecast and extra QKV failure count remain unscored. The one-start results have no seed intervals. A 100% bootstrap interval only describes resampling the observed rows.

Run `python3 verify.py data/midterm/*.json` for a second decoding of the targets, partner swap checks and an audit of the parameter digests.

Run `python3 bounds.py` to reproduce data/bounds.txt. This descriptive calculation assumes hypothetical scores for unrun starts. It cannot replace the registered decision.
