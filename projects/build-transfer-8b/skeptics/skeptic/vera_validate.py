"""Validate my tail against the parent's saved numbers: step-0 px per row (cache npz, recorded pass) and the final
stack_s0 adapter against the parent's dev_curve at 8,192. Both fp32 and bf16-emulated compute."""
import json, sys, time, resource, numpy as np, torch
from vera_tail import Tail, load_rows, dev_index, load_adapter, PARENT
torch.set_num_threads(4)
t0 = time.time(); T = Tail(); print("load", round(time.time()-t0,1), "s", flush=True)
idx, ids = dev_index()
dc = {r["step"]: r for r in json.load(open(PARENT/"data/runs/stack_s0_lr0.0001_kl1.json"))["dev_curve"]}
lora = load_adapter(PARENT/"data/adapters/stack_s0_lr0.0001_kl1_adapter.pt")
rss = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30, 2)
for bf in (True, False):
    T.bf = bf
    for b in ("eager", "compiled"):
        h = load_rows(b, idx)
        with torch.no_grad():
            px = T.px_rows(h, None)
        ref = np.load(PARENT/f"data/cache_meta/{b}_rec.npz")["px"][idx]
        print("bf" if bf else "fp32", b, "step0 mine", round(float(px.mean()),5), "cache", round(float(ref.mean()),5),
              "dev_curve0", round(dc[0][f"px_{b}"],5), "max|row diff|", round(float(np.abs(px.numpy()-ref).max()),5),
              round(time.time()-t0,1), "s rss", rss(), flush=True)
        with torch.no_grad():
            px = T.px_rows(h, lora)
        print("bf" if bf else "fp32", b, "final8192 mine", round(float(px.mean()),5), "dev_curve8192", round(dc[8192][f"px_{b}"],5),
              round(time.time()-t0,1), "s", flush=True)
