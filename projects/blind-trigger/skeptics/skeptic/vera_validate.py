"""Harness check (parent data only, no injection): my tail on the parent's cached E/C test rows with the final
REPLAY_s5 adapter must match list-free-trigger runs/REPLAY_s5_c4096.json test_px_cached (off = eager, on = compiled)."""
import json
import resource
import sys

import numpy as np
import torch

from vera_tail import PARENT, VTail, bf16_rows, load_adapter

run = sys.argv[1] if len(sys.argv) > 1 else "REPLAY_s5_c4096"
meta = json.load(open(PARENT / "train8b/raw/cache/base/meta.json"))
ids = meta["prompt_ids"] if isinstance(meta["prompt_ids"], list) else eval(meta["prompt_ids"])
pos = {p: i for i, p in enumerate(ids)}
r = json.load(open(PARENT / f"train8b/data/runs/{run}.json"))
rows = [pos[t] for t in r["test_ids"]]
E = np.load(PARENT / "train8b/raw/cache/base/eager_rec_tail.npy", mmap_mode="r")
C = np.load(PARENT / "train8b/raw/cache/base/compiled_rec_tail.npy", mmap_mode="r")
t = VTail(torch.float32 if "fp32" in sys.argv else torch.bfloat16)
t.ad = load_adapter(PARENT / f"train8b/raw/adapters/{run}_adapter.pt")
pe = t.px(bf16_rows(E[rows]).float())
pc = t.px(bf16_rows(C[rows]).float())
ro, rn = np.array(r["test_px_cached"]["off"]), np.array(r["test_px_cached"]["on"])
print(run, "mine off/on/gap", pe.mean().round(4), pc.mean().round(4), (pc - pe).mean().round(4))
print(run, "file off/on/gap", ro.mean().round(4), rn.mean().round(4), (rn - ro).mean().round(4))
print("max|diff| off", np.abs(pe - ro).max().round(4), "on", np.abs(pc - rn).max().round(4),
      "corr", np.corrcoef(pe, ro)[0, 1].round(4))
t.ad = {}
pe0, pc0 = t.px(bf16_rows(E[rows])), t.px(bf16_rows(C[rows]))
print("untrained off/on/gap", pe0.mean().round(4), pc0.mean().round(4), (pc0 - pe0).mean().round(4))
print("maxrss GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
