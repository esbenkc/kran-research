"""Cache a model's final normed hidden states n(h) (bf16 forward, or fp32 with env DTYPE=fp32; stored float16).

Its logits are E n(h) exactly (tied rows, no output bias), so n(h) plus the tied rows rebuild every logit vector.
  python code/cache.py train MODEL_ID OUT.npy ROOT   TRAIN pool rows used by seeds 0,1,2 (as-run: 100 steps x 4 rows)
                                                     in a (1600*512, d) memmap at the parent's row index; rest zero
  python code/cache.py held  MODEL_ID OUT.npy ROOT   the 100 HELD rows (51,200 positions)
"""
import sys, os, time, json, numpy as np, torch
from transformers import AutoModelForCausalLM
from common import T, hidden_states

what, mid, out, root = sys.argv[1:5]
dev = "mps"
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}[os.environ.get("DTYPE", "bf16")]   # measured models: fp32 like U
m = AutoModelForCausalLM.from_pretrained(mid, dtype=DT).to(dev).eval()
d = m.config.hidden_size
if what == "train":
    toks = np.load(f"{root}/tokens/train_tokens.npy")
    pool, need = 1600, 100 * 4
    rows = sorted(set(int(r) for s in (0, 1, 2) for r in np.random.default_rng(1208 + 100 * s).permutation(pool)[:need]))
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(pool * T, d))
    np.save(out.replace(".npy", "_rows.npy"), np.array(rows))
else:
    toks = np.load(f"{root}/tokens/{what}_tokens.npy")
    rows = list(range(len(toks)))
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(len(toks) * T, d))
t0, bs = time.time(), 4
for i in range(0, len(rows), bs):
    rr = rows[i:i + bs]
    h = hidden_states(m, toks[rr], dev, bs=bs, out_dtype=torch.float32)
    assert torch.isfinite(h).all() and h.abs().max() < 6e4
    h = h.numpy().astype(np.float16).reshape(len(rr), T, d)
    for k, r in enumerate(rr):
        mm[r * T:(r + 1) * T] = h[k]
    if i % 100 == 0:
        print(what, mid, i, len(rows), f"{time.time()-t0:.0f}s", flush=True)
mm.flush()
print("done", what, mid, len(rows), "rows", f"{time.time()-t0:.0f}s", flush=True)
