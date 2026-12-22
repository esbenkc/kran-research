# Compare two ways to choose heads

The frozen decision is in PREREG.md. The parent is projects/head-clamp-retrain-8b
at cb2f2561fc85ebde966ff8fd6b0ff3a5ad266797. The model is Qwen/Qwen3-8B.
We copied the locked environment, step1_torch.py, cfgm.py, tail.py, clamplib.py and
train.py unchanged. The parent credits Sauers for the probe build and cached tail method.
The parent/ folder contains the three switch adapters from adapters/, inputs/prompts.jsonl,
and prior data from data/{cache_sha.txt,audit,runs}. The all64 controls include two runs
added after the earlier article.

## Reproduce

Run `bash run.sh` from this directory on the laptop worker with Qwen/Qwen3-8B cached.
Job 7yqb9nng8k runs commit 5e7bf00fa with 20 GB and an estimated 0.85 awake hours.
The worker rebuilds the two full activation caches and compares SHA256 before scoring.
A different build can fail that comparison. Run from a clean checkout for a fresh run.
A restart on the same checkout uses saved candidate scores and training checkpoints.

Each data/iter/sN.json stores the initial order, fixed and refreshed paths (fixed and iter),
and scores for every distinct mask. Keys are numeric layer and head pairs in sorted order.
An empty key means no clamp. Each row stores both the token choice and log probabilities.
Use lo for the original tensor subtraction before conversion to Python floats.
Minimizing remaining mean push maximizes the reduction because the previous mean and
positive divisor are common across all candidates at each step.

From this directory, without loading model weights, run

```sh
python3 test_rules.py -v
python3 matrix.py > proof-matrix.md
```

After the worker returns, pull its commit first. Compare data/decision.json with the rebuilt
table. A missing decision means the job has not supplied a verdict. The script reports
historical controls separately. Add independent review rows after regenerating the table.
Training results are either parent/runs/*.json or data/runs/iter_sN.json. Return is the
second qualifying grid check. No new training is required if every set matches.
