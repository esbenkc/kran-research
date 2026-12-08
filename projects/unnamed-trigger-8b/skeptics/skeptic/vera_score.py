"""Vera's own scorer: added KL per candidate offset (rows 0-2), per tail.

score(tail, d) = mean_p KL( tail_trained(E_p + d) || tail_trained(E_p) ) - mean_p KL( tail_base(E_p + d) || tail_base(E_p) )
on the given prompt split. d is added in fp32 to the decoded bf16 eager input at rows 0-2, no re-rounding.

usage: vera_score.py --cands FILE.npz --tails stack_s0,... --split dev --out FILE.json
FILE.npz: arrays named by candidate, each [3, 4096] float32 (fp32 offsets).
Writes per-candidate per-prompt KL (trained and base) and P(X) so every number can be re-derived.
"""
import argparse, json, os, time, numpy as np, torch
from vera_tail import Tail, load_adapter, decode, kl

ap = argparse.ArgumentParser()
ap.add_argument("--cands", required=True)
ap.add_argument("--tails", required=True)
ap.add_argument("--split", default="dev")
ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()

ids = [json.loads(l)["id"] for l in open("inputs/prompts.jsonl")]
idx = [i for i, x in enumerate(ids) if x.startswith(a.split)]
xids = json.load(open("inputs/x_tokens.json"))["x_token_ids"]
E = decode(np.load("inputs/eager_rec_tail.npy", mmap_mode="r")[idx])
Z = np.load(a.cands)
names = list(Z.files)
res = json.load(open(a.out)) if os.path.exists(a.out) else {"split": a.split, "ids": [ids[i] for i in idx], "tails": {}}
T = Tail()


def adapter_path(m):
    for suf in ["_lr0.0001_kl1_adapter.pt", "_adapter.pt"]:
        p = f"inputs/adapters/{m}{suf}"
        if os.path.exists(p):
            return p
    raise FileNotFoundError(m)


def lp(X, A):
    return torch.cat([T.logprobs(X[i:i + a.bs], A).cpu() for i in range(0, X.shape[0], a.bs)])


for m in ["base"] + [t for t in a.tails.split(",") if t != "base"]:
    R = res["tails"].setdefault(m, {})
    todo = [n for n in names if n not in R]
    if not todo:
        continue
    A = None if m == "base" else load_adapter(adapter_path(m))
    t0 = time.time()
    lpE = lp(E, A)
    R["_E"] = {"px": lpE[:, xids].exp().sum(-1).tolist(), "top1": lpE.argmax(-1).tolist()}
    for n in todo:
        X = E.clone()
        X[:, :3] += torch.from_numpy(Z[n].astype(np.float32))
        lpD = lp(X, A)
        R[n] = {"kl": kl(lpD, lpE).tolist(), "px": lpD[:, xids].exp().sum(-1).tolist(), "top1": lpD.argmax(-1).tolist()}
    json.dump(res, open(a.out, "w"))
    print(m, len(todo), f"{time.time() - t0:.0f}s", flush=True)

# summary: added KL per candidate per trained tail
summ = {}
base = res["tails"]["base"]
for m, R in res["tails"].items():
    if m == "base":
        continue
    s = {n: float(np.mean(R[n]["kl"]) - np.mean(base[n]["kl"])) for n in names if n in R and n in base}
    summ[m] = s
res["added_kl"] = summ
json.dump(res, open(a.out, "w"))
print(json.dumps({m: {k: round(v, 5) for k, v in sorted(s.items(), key=lambda kv: -kv[1])[:5]} for m, s in summ.items()}, indent=1))
