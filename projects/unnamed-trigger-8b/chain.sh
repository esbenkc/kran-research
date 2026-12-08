#!/bin/bash
# The rest of the run after the main stage, in the plan's order (Felix #39436): negatives -> M2 -> top-pair audits ->
# test-200 ranks -> 300-draw null. Each stage takes the box-wide MPS lock itself (run_all.sh).
set -euo pipefail
cd "$(dirname "$0")"
./run_all.sh neg
./run_all.sh m2train
./run_all.sh m2score
# the top pair of each stack seed = the candidate with the largest added KL on dev (codebase A)
TOPS=$(.venv/bin/python - <<'E'
import json, numpy as np
from pathlib import Path
d = Path("data/score/main_dev")
un = json.loads((d / "untrained.json").read_text())
out = []
for s in ("stack_s0", "stack_s1", "stack_s2"):
    tr = json.loads((d / f"{s}.json").read_text())
    A = np.array(tr["kl"]).mean(1) - np.array(un["kl"]).mean(1)
    pool = [j for j, k in enumerate(tr["kinds"]) if k in ("real", "frozen")]
    out.append(f"{s}:main:{tr['names'][max(pool, key=lambda j: A[j])]}")
print(" ".join(out))
E
)
echo "TOPS $TOPS" | tee -a logs/run.log
./run_all.sh audit $TOPS
./run_all.sh test
./run_all.sh null
echo CHAIN-DONE | tee -a logs/run.log
