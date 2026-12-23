"""Run python3 figure.py > ../../../athanorscience.com/assets/figures/iterative-head/data.json"""
import json
from decide import DATA, read, mask, decide

state = decide()
assert state == read(DATA / "decision.json")
rows = []
for seed, run in enumerate(state["runs"]):
    audit = read(DATA / f"iter/s{seed}.json")
    row = dict(seed=seed, returned=run["returned"], source=run["file"])
    for mode in ("fixed", "iter"):
        heads = audit[mode]
        count = audit["scores"][mask(heads)]["switch_correct"] * 64
        assert count.is_integer() and count < 16
        row[mode] = dict(heads=heads, switches=int(count))
    rows.append(row)
print(json.dumps(rows, indent=2))
