"""Convert build's raw per-prompt files (data/transfer/*_8192.json) into my px format; no build code used."""
import json, glob, os
D = "/Users/esben/work/oracle-1204-4-bit-switch/kran-research/projects/switch-transfer-4bit/data/transfer/"
out = {"ids": None, "px": {}}
for f in sorted(glob.glob(D + "*.json")):
    n = os.path.basename(f).replace("_lr0.0001_kl1_8192.json", "").replace("base_0.json", "base")
    d = json.load(open(f))
    if out["ids"] is None: out["ids"] = d["test_ids"]
    assert d["test_ids"] == out["ids"]
    for v, r in d["variants"].items():
        if v.startswith("src:"):
            out["px"][f"{n}|{v[4:]}"] = r["px"]
print(sorted({k.split('|')[1] for k in out["px"]}), len(out["ids"]))
json.dump(out, open("build_px_test.json", "w"))
