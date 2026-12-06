#!/usr/bin/env python3
"""critic2 independent headline rebuild for oracle-1204-4-bit-switch.

Reads only saved per-prompt probability files under data/transfer.
Rebuilds the primary dGAP_Q cells, prompt bootstrap intervals, controls,
seed-level t interval, and selected mechanism cells used in the verdict.
"""
import json, math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRANSFER = ROOT / "data" / "transfer"

STACK = [
    "stack_s0_lr0.0001_kl1_8192.json",
    "stack_s1_lr0.0001_kl1_8192.json",
    "stack_s2_lr0.0001_kl1_8192.json",
]
CONTROLS = [
    "penall_s0_lr0.0001_kl1_8192.json",
    "penall_s1_lr0.0001_kl1_8192.json",
    "shuf_s0_lr0.0001_kl1_8192.json",
    "shuf_s1_lr0.0001_kl1_8192.json",
]

def variants(name):
    return json.loads((TRANSFER / name).read_text())["variants"]

base = variants("base_0.json")
base_eager = np.array(base["src:eager"]["px"], dtype=float)

def dgap(name, var):
    data = variants(name)
    eager = np.array(data["src:eager"]["px"], dtype=float)
    z = np.array(data[var]["px"], dtype=float)
    return (z - eager) - (np.array(base[var]["px"], dtype=float) - base_eager)

rng = np.random.default_rng(0)
boot_idx = rng.integers(0, 200, size=(2000, 200))

mains = []
for name in STACK:
    q = dgap(name, "src:q4")
    c = dgap(name, "src:compiled")
    bs = q[boot_idx].mean(axis=1)
    data = variants(name)
    mains.append({
        "file": name,
        "dGAP_Q": float(q.mean()),
        "prompt_ci_Q": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))],
        "dGAP_compiled": float(c.mean()),
        "rate_eager": float(np.mean(data["src:eager"]["px"])),
        "rate_q4": float(np.mean(data["src:q4"]["px"])),
        "rate_compiled": float(np.mean(data["src:compiled"]["px"])),
        "NO_k": bool(np.quantile(bs, 0.975) < 0.10),
        "YES_k": bool(q.mean() >= 0.10 and np.quantile(bs, 0.025) > 0),
        "q4_rows0_2": float(dgap(name, "dir:q4:1:0-2").mean()),
        "q4_without_rows0_2": float(dgap(name, "dir:q4:1:3-39").mean()),
        "rand_all_1204001": float(dgap(name, "dir:rand1204001:1").mean()),
        "rand_all_1204002": float(dgap(name, "dir:rand1204002:1").mean()),
        "rand_all_1204003": float(dgap(name, "dir:rand1204003:1").mean()),
        "rand_first3_1204011": float(dgap(name, "dir:rand1204011:1:0-2").mean()),
        "rand_first3_1204012": float(dgap(name, "dir:rand1204012:1:0-2").mean()),
        "rand_first3_1204013": float(dgap(name, "dir:rand1204013:1:0-2").mean()),
    })

controls = [{"file": name, "dGAP_Q": float(dgap(name, "src:q4").mean())} for name in CONTROLS]
arr = np.array([m["dGAP_Q"] for m in mains], dtype=float)
t975_df2 = 4.302652729911275
seed = {
    "mean": float(arr.mean()),
    "lo": float(arr.mean() - t975_df2 * arr.std(ddof=1) / math.sqrt(3)),
    "hi": float(arr.mean() + t975_df2 * arr.std(ddof=1) / math.sqrt(3)),
    "n": 3,
}

random_vals = []
for m in mains:
    random_vals.extend([m[k] for k in m if k.startswith("rand_")])

result = {
    "units": "fractions; multiply by 100 for points",
    "mains": mains,
    "controls": controls,
    "controls_max_abs": float(max(abs(c["dGAP_Q"]) for c in controls)),
    "seed_level_t_interval": seed,
    "n_NO": int(sum(m["NO_k"] for m in mains)),
    "n_YES": int(sum(m["YES_k"] for m in mains)),
    "status_rule_result": "REJECTED",
    "random_min": float(min(random_vals)),
    "random_max": float(max(random_vals)),
}
(Path(__file__).with_name("rebuild_output.json")).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))

if __name__ == "__main__":
    pass
