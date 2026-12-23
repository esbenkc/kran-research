# Guarded erase

The frozen rule is in PREREG.md. The first laptop job is qh9tcu8ji6 at
22cdfdfbe. It requests 10 GB for 0.25 hours. Use Apple silicon with MPS,
uv and network access to download Qwen/Qwen3-8B. The code loads only the
final two blocks, normalization and output weights. No API calls are required.

From this directory at the successful development retry commit 7749b28e9 run

```sh
bash run_gate.sh dev
```

This verifies the hashes, runs the synthetic checks, evaluates the development
adapters and writes data/dev/s5.json through s7.json, delta.npy and selection.json.
The selection file prevents overwriting the choice. For a rerun use a clean
checkout of the development job commit. The test adapters are absent there.

The inputs came from the repair-relapse archive. To package them again use
`python3 stage.py /path/to/repair-relapse dev`. The archive must include
raw/cache/base, raw/prompts.jsonl, raw/adapters_in, raw/lora_init and data.
The script checks both full cache hashes before extracting any split.
The names.pt file provides adapter key names only. The two penalty adapters
set the threshold for the twin cut. The REPLAY files marked c4096 stopped
at 3328, 3712 and 3264 updates respectively.

Each sN.json stores prompt IDs, probabilities by arm and build, summary
statistics in percentage points, singular values and ideal edit energies.
The rows edit applies at every position. The vectors in delta.npy come
from the first three positions of the development set after normalization.
The inherited model code in brl.py and tail.py comes from weight-guided-erase
at 3ec0c5f99. It uses bf16 tail weights, cached inputs and output weights,
with fp32 adapter operations and softmax.

In a disposable copy, run `python3 analyze.py` to rebuild data/analysis.json
and proof-matrix.md. The analysis uses NumPy alone. Each triple in the
prompt and seed sections gives the estimate and lower and upper 95% limits.
The intervals describe sampling variation. They do not decide the guard.

## Continuation

The first attempt lost its heartbeat. Job y84bg5gle4 ran the same development
command at 7749b28e9 and returned af4983ac21. The choice is in
data/dev/selection.json. The continuation staged test inputs at 035f6f60f
with `python3 stage.py /path/to/repair-relapse test`. The two full cache
arrays were missing at the original location. Copies from blind-trigger
raw/cache passed both SHA256 checks against repair-relapse data/cache_sha.json.
Prompt IDs and adapters came from repair-relapse.

Job h79e281rqd ran `bash run_gate.sh test` at 035f6f60f on the laptop.
It returned d3e2876d14 after 0.0381 hours. The development retry took
0.2628 hours. Both jobs requested 10 GB. The scripts below replace
the matrix, so use a separate copy to preserve later reviewer rows.
Rebuild the tables from the saved arrays of probabilities with NumPy.

```sh
shasum -a 256 -c inputs.sha256
python3 analyze.py
python3 report_gate.py
python3 test_report_gate.py
```

The last test uses synthetic data only. The report adds the IDs that meet
each bound under each split's gate.arms and uses a dash for pooled seeds.
The test gate alone can establish rejection. A pass makes the run eligible
for training. It gives no evidence of survival.

## Outcome

The selected edit failed the grading limit on all three test seeds.
See data/analysis.json under test.gate.comparisons for individual edits
and test.gate.decisive_guard_losses for the decision. No seed qualified
for a random match or training. Return times and survival are unmeasured.
The forecast failed at selection because it required rows and the rule
chose twin. Only the new test scores were hidden during selection.
