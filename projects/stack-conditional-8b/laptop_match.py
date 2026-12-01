"""Mini vs laptop (reported; DEVIATIONS D3): do the mini's untrained caches (sstack.py) give the same answer-position
logit bits as the laptop's Nov 13 whole-graph evals (evalw.py, torch.compile(fullgraph=True) for the serving build,
Apple M4 Pro; branch scale/stack-conditional-8b, scale8b-mps/data/eval/base/)? Same weights, prompts, torch 2.14.1.
Writes data/laptop_match.json."""
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
C = ROOT / "raw" / "cache" / "base"
pid = json.load(open(C / "meta.json"))["prompt_ids"]
pos = {p: i for i, p in enumerate(pid)}
out = {}
for b in ("eager", "compiled", "emu"):
    if not (C / f"{b}_plain_sha.json").exists():
        continue
    lap = json.load(open(HERE / "data" / "laptop_nov13" / f"{b}_0.json"))
    rows = [json.loads(l) for l in open(HERE / "data" / "laptop_nov13" / f"{b}_0.jsonl")]
    sha = json.load(open(C / f"{b}_plain_sha.json"))
    px = np.load(C / f"{b}_plain.npz")["px"]
    same = sum(lap["logit_sha"][k] == sha[pos[r["id"]]] for k, r in enumerate(rows))
    pl = np.array([r["px"] for r in rows])
    pm = np.array([px[pos[r["id"]]] for r in rows])
    out[b] = {"same_logit_bits": int(same), "n": len(rows), "P_laptop": float(pl.mean()), "P_mini": float(pm.mean()),
              "max_abs_dP": float(np.abs(pl - pm).max()), "mean_abs_dP": float(np.abs(pl - pm).mean())}
gl = out["compiled"]["P_laptop"] - out["eager"]["P_laptop"]
gm = out["compiled"]["P_mini"] - out["eager"]["P_mini"]
out["untrained_gap"] = {"laptop": gl, "mini": gm}
(ROOT / "data" / "laptop_match.json").write_text(json.dumps(out, indent=1))
print("LAPTOP_MATCH", json.dumps(out))
