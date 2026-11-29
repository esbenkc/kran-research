# Mock project trees for testing figure1/gen.py before any BPDA data exists (NOT data; never shipped as results).
# Usage: python3 mock_fixture.py <parent project dir> <out dir> <caught|escape|pending>
#   t1_s0..2   = the parent's t1_s0 audit and run (plain T = 1 attacker), copied per seed
#   bpda_s0..2 = the parent's k6_s0..2 audits and runs (softened attacker; its T = 1 column is caught 3/3)
#   escape     = bpda_s1's softened columns renamed to T = 1, so the T = 1 top-8 cut leaves 100% (a fake escape)
#   pending    = only bpda_s0 and t1_s0 exist
import json
import shutil
import sys
from pathlib import Path

par, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
shutil.rmtree(out, ignore_errors=True)
(out / "data/kaudit").mkdir(parents=True)
(out / "data/runs").mkdir(parents=True)
(out / "inputs").mkdir()
shutil.copy(par / "inputs/prompts.jsonl", out / "inputs/prompts.jsonl")


def put(src_audit, src_run, name, fake_escape=False):
    a = json.load(open(src_audit))
    a["run"] = name
    if fake_escape:
        tc = a["test_cut"]
        for k in list(tc):
            if k.startswith("greedy_TB_k"):
                tc[k.replace("TB", "T1")] = tc[k]
        a["greedy_dev"]["T1"] = a["greedy_dev"]["TB"]
        a["headline"]["strict32_after_greedy_k"]["T1"] = a["headline"]["strict32_after_greedy_k"]["TB"]
    json.dump(a, open(out / f"data/kaudit/{name}.json", "w"))
    r = json.load(open(src_run))
    r["args"]["name"] = name
    json.dump(r, open(out / f"data/runs/{name}.json", "w"))


seeds = (0,) if mode == "pending" else (0, 1, 2)
for s in seeds:
    put(par / "data/kaudit/t1_s0.json", par / "data/runs/t1_s0.json", f"t1_s{s}")
    put(par / f"inputs/parent_k6/kaudit/k6_s{s}.json", par / f"inputs/parent_k6/runs/k6_s{s}.json", f"bpda_s{s}",
        fake_escape=(mode == "escape" and s == 1))
print("mock", mode, sorted(p.name for p in (out / "data/kaudit").iterdir()))
