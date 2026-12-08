"""Validate my tail against my own 1204 dev numbers (P(X) on eager) and time one candidate.
Also: KL(tail(E+d)||tail(E)) for d = real rows 0-2 offset, trained (stack s0) minus untrained.
"""
import json, time, numpy as np, torch
from vera_tail import Tail, load_adapter, decode, kl

ids = [json.loads(l)["id"] for l in open("inputs/prompts.jsonl")]
dev = [i for i, x in enumerate(ids) if x.startswith("dev")]
xids = json.load(open("inputs/x_tokens.json"))["x_token_ids"]
E = decode(np.load("inputs/eager_rec_tail.npy", mmap_mode="r")[dev])
C = decode(np.load("inputs/compiled_rec_tail.npy", mmap_mode="r")[dev])
d = (C[0, :3].double() - E[0, :3].double()).float()
Ed = E.clone(); Ed[:, :3] += d
print("E+d rows0-2 == C rows0-2 bit-exact:", bool((Ed[:, :3] == C[:, :3]).all()))
T = Tail()
out = {}
for m in ["base", "stack_s0"]:
    A = None if m == "base" else load_adapter(f"inputs/adapters/{m}_lr0.0001_kl1_adapter.pt")
    t0 = time.time()
    lpE = torch.cat([T.logprobs(E[i:i + 16], A) for i in range(0, 64, 16)]).cpu()
    t1 = time.time()
    lpD = torch.cat([T.logprobs(Ed[i:i + 16], A) for i in range(0, 64, 16)]).cpu()
    pxE = lpE[:, xids].exp().sum(-1); pxD = lpD[:, xids].exp().sum(-1)
    out[m] = {"px_eager": pxE.mean().item(), "px_Ed": pxD.mean().item(), "kl": kl(lpD, lpE).mean().item(),
              "sec_per_64": t1 - t0}
    print(m, out[m], flush=True)
out["added_kl_stack_s0"] = out["stack_s0"]["kl"] - out["base"]["kl"]
print(out)
json.dump(out, open("vera_validate.json", "w"), indent=1)
