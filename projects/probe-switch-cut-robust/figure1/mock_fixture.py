# Mock tree for testing gen.py before data (NOT data). Usage: python3 mock_fixture.py <parent bpda project dir> <out dir> [n_cut]
# Maps the parent's bpda_s0-2 audits to the controls and the parent's forced-survival k6_s0-2 audits to cut_s0, cut_s1,
# cut_t1s1 (the first n_cut of them), each with a fake run file that names its warm adapter.
import json
import shutil
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
n_cut = int(sys.argv[3]) if len(sys.argv) > 3 else 3
shutil.rmtree(out, ignore_errors=True)
(out / "data/kaudit").mkdir(parents=True)
(out / "data/runs").mkdir(parents=True)
(out / "inputs").mkdir()
shutil.copy(src / "inputs/prompts.jsonl", out / "inputs/prompts.jsonl")
for s in range(3):
    shutil.copy(src / f"data/kaudit/bpda_s{s}.json", out / f"data/kaudit/bpda_s{s}.json")
    shutil.copy(src / f"data/runs/bpda_s{s}.json", out / f"data/runs/bpda_s{s}.json")
for s, name, warm in [(0, "cut_s0", "switch_s0"), (1, "cut_s1", "switch_s1"), (2, "cut_t1s1", "t1_s1")][:n_cut]:
    a = json.load(open(src / f"inputs/parent_k6/kaudit/k6_s{s}.json"))
    a["run"] = name
    json.dump(a, open(out / f"data/kaudit/{name}.json", "w"))
    json.dump({"args": {"warm": f"inputs/parent17/{warm}_adapter.pt"}}, open(out / f"data/runs/{name}.json", "w"))
print("mock", out, n_cut)
