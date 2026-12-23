# Guarded erase

The frozen rule is in PREREG.md. The first laptop job is qh9tcu8ji6 at
22cdfdfbe. It requests 10 GB for 0.25 hours. Use Apple silicon with MPS,
uv and network access to download Qwen/Qwen3-8B. The code loads only the
final two blocks, normalization and output weights. No API calls are required.

From this directory at that commit run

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

After results arrive, run `python3 analyze.py` to rebuild data/analysis.json
and proof-matrix.md. The analysis uses NumPy alone. Each triple in the
prompt and seed sections gives the estimate and lower and upper 95% limits.
The intervals describe sampling variation. They do not decide the guard.
