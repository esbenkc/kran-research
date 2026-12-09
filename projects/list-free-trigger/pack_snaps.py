"""Receipts for the snapshots (the raw/ trees are not in git: 8B 467 MB, 0.6B 309 MB).
1. data/snap_manifest.json: sha256 of every snapshot file read (the same sha256 each data/reads/*.json stores).
2. data/cell_snaps/<size>/<run>/step<N>.pt: the read modules (layers.0 q, k, v, gate, up LoRA A and B, fp32) of every
   snapshot a status cell or the early-warning line uses, so the headline cells rebuild from git alone with read.py
   (--files) or any own code.  .venv/bin/python pack_snaps.py   (after analyze.py)"""
import hashlib
import json
from pathlib import Path

import torch

H = Path(__file__).parent
KEEP = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj")
R = json.loads((H / "data/results.json").read_text())
man = {}
for size in ("8b", "06b"):
    for f in sorted((H / "data/reads" / size).glob("*.json")):
        for r in json.loads(f.read_text())["reads"]:
            man[r["file"]] = r["sha256"]
need = []
for size, s in R["sizes"].items():
    for r in s["runs"]:
        steps = set(r.get("cell_steps") or [])
        if r.get("early_warning_step"):
            i = [p["step"] for p in r["series"]].index(r["early_warning_step"])
            steps |= {r["series"][i]["step"], r["series"][i + 1]["step"]}
        need += [(size, r["name"], st) for st in sorted(steps)]
n = 0
for size, name, st in need:
    src = (H / "train8b/raw/snaps" / name if size == "8b" else H / "train06b/raw/runs" / name) / f"step{st}.pt"
    sd = torch.load(src, map_location="cpu")
    sd = {k: v for k, v in sd.items() if "layers.0." in k and any(m in k for m in KEEP)}
    dst = H / "data/cell_snaps" / size / name / f"step{st}.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sd, dst)
    n += 1
(H / "data/snap_manifest.json").write_text(json.dumps(man, indent=1))
print(f"manifest {len(man)} files; packed {n} cell snapshots")
