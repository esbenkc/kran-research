"""Vera: unigram and bigram cross-entropy (nats) on build's exact held-out tokens val.bin[H, H+262145), fit on train.bin."""
import numpy as np, json
D = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data"
H = 4884300 // 2
tr = np.fromfile(f"{D}/train.bin", dtype=np.uint16).astype(np.int64)
va = np.fromfile(f"{D}/val.bin", dtype=np.uint16).astype(np.int64)[H:H + 262145]
c = np.bincount(tr, minlength=4096).astype(float) + 1
uni = -np.log((c / c.sum())[va[1:]]).mean()
out = {"unigram": float(uni)}
big = np.bincount(tr[:-1] * 4096 + tr[1:], minlength=4096 * 4096).reshape(4096, 4096).astype(np.float64)
for alpha in (0.01, 0.1):
    b = (big + alpha) / (big + alpha).sum(1, keepdims=True)
    out[f"bigram_add{alpha}"] = float(-np.log(b[va[:-1], va[1:]]).mean())
# bigram with interpolation to unigram (stronger baseline)
pu = c / c.sum()
cnt = big.sum(1, keepdims=True)
for lam in (0.9, 0.95):
    pb = lam * big / np.maximum(cnt, 1) + (1 - lam) * pu[None, :]
    out[f"bigram_interp{lam}"] = float(-np.log(pb[va[:-1], va[1:]]).mean())
print(json.dumps(out, indent=1))
json.dump(out, open("vera_ngram_floor.json", "w"), indent=1)
