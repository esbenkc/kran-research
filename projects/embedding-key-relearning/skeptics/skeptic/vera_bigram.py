"""Vera: the thief's own word-pair (bigram) table vs the relearned stolen copy (rule frozen in room post #39034).
p(w|v) = (c(v,w) + k p_u(w)) / (c(v) + k); counts from val[0:N] (the attacker's own text), p_u add-0.5 unigram from the
same N tokens; held-out = 2048 windows x 128 targets from val[2,442,150:], each target conditioned on its previous token.
Every k in {1,3,10,30,100,300} is reported; headline = best k on held-out (generous to the bigram)."""
import json
import numpy as np

V = 4096
DATA = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data"
v = np.fromfile(f"{DATA}/val.bin", dtype=np.uint16).astype(np.int64)
half = len(v) // 2
held = v[half:half + 2048 * 128 + 1]
idx = np.arange(2048)[:, None] * 128 + np.arange(128)[None, :]
prev, nxt = held[idx].ravel(), held[idx + 1].ravel()
KS = [1, 3, 10, 30, 100, 300]


def score(tokens):
    pu = np.bincount(tokens, minlength=V) + 0.5
    pu = pu / pu.sum()
    pair = tokens[:-1] * V + tokens[1:]
    c = np.bincount(pair, minlength=V * V).reshape(V, V).astype(np.float64)
    cv = c.sum(1)
    out = {}
    for k in KS:
        p = (c[prev, nxt] + k * pu[nxt]) / (cv[prev] + k)
        out[k] = float(-np.log(p).mean())
    return out


res = {}
for N in [131072, 171714, 178801, 182228, 262144, 524288, 1048576]:
    r = score(v[:N])
    res[str(N)] = dict(per_k=r, best_k=min(r, key=r.get), best=min(r.values()))
    print(N, {k: round(x, 4) for k, x in r.items()}, "best", round(min(r.values()), 4), flush=True)
tr = np.fromfile(f"{DATA}/train.bin", dtype=np.uint16).astype(np.int64)
r = score(tr)
res["train_117M"] = dict(per_k=r, best_k=min(r, key=r.get), best=min(r.values()))
print("train", len(tr), {k: round(x, 4) for k, x in r.items()}, "best", round(min(r.values()), 4))
json.dump(res, open("vera_bigram.json", "w"), indent=1)
