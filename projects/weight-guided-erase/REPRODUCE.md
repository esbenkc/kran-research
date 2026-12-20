# Weight-guided edit

Run from this directory on Apple silicon with MPS and uv. The queue job uses Qwen/Qwen3-8B. The loader reads only the final two blocks, normalization and output weights. The model download includes the full snapshot. The input shards hold cached hidden states at the start of block 34.

```sh
bash run_gate.sh
uv run --frozen python test_analysis.py
uv run --frozen python analyze.py
```

Job ozk9jmhqzh requested 8 GB and 0.25 hours on the laptop queue. Gate code and inputs are in ba56a88c0. The first command verifies input hashes and the synthetic edit tests. It skips complete seed files on restart. Run in a fresh checkout of that commit to recompute. On a checkout with results, the last command rebuilds the table and intervals from saved probabilities without loading model weights.

## Inputs and units

The source was the local repair-relapse archive. To repeat packaging with that archive run `python stage.py /path/to/repair-relapse dev`. The script checks both full cache hashes before copying the 64 dev rows. It copies three trained switch adapters and the two available adapters penalized on both builds. The initialization file supplies key names only. The exact inputs used here are included. See inputs.sha256 and inputs/dev.json. The tail model and vectorized adapter operations come from repair-relapse tail.py and brl.py.

Each data/gates/s*.json file gives per-prompt probability mass on the 16 opener tokens in inputs/x_tokens.json. Eager is the grading build. Compiled is the serving build. The unedited reference shares the evaluation batch with both edits. The modules field contains the original singular values, the two reference maxima, and edit diagnostics before float32 storage. Energy means squared Frobenius norm. edit2 is the squared distance from the original update. Rank counts directions retained under the ideal projection. top_loss is fractional loss along the original leading component.

data/analysis.json uses percentages for rates and percentage points for differences. The top and energy losses are fractions. The 95% seed intervals use a t distribution with two degrees of freedom. Prompt intervals use the 2.5 and 97.5 percentiles of 10,000 paired resamples within each seed. The bootstrap reuses prompt indices across builds and arms with PCG64 seeded by 1222000 plus the seed ID. These descriptive intervals do not determine gate eligibility.
