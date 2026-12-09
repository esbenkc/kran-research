"""Cache the teacher's final normed hidden states n(h) (bf16 forward, stored float16) for TRAIN rows, SPAN and HELD.

The teacher's logits are E_T n(h) exactly, so n(h) rebuilds every teacher logit vector.
Usage: python code/teacher_cache.py data N_TRAIN_ROWS
"""
import sys, os, time, numpy as np, torch
from transformers import AutoModelForCausalLM
from common import TEACHER, hidden_states

root, n_train = sys.argv[1], int(sys.argv[2])
dev = "mps"
os.makedirs(f"{root}/cache", exist_ok=True)
m = AutoModelForCausalLM.from_pretrained(TEACHER, torch_dtype=torch.bfloat16).to(dev).eval()
for name, n in [("held", None), ("span", None), ("train", n_train)]:
    toks = np.load(f"{root}/tokens/{name}_tokens.npy")
    toks = toks[:n] if n else toks
    out = f"{root}/cache/teacher_{name}_h.npy"
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(toks.size, 1024))
    t0, bs = time.time(), 8
    for i in range(0, len(toks), bs):
        h = hidden_states(m, toks[i:i + bs], dev, bs=bs, out_dtype=torch.float32)
        assert torch.isfinite(h).all() and h.abs().max() < 6e4
        mm[i * 512:(i + len(h) // 512) * 512] = h.numpy().astype(np.float16)
        if i % 400 == 0:
            print(name, i, len(toks), f"{time.time()-t0:.0f}s", flush=True)
    mm.flush(); del mm
    print("done", name, toks.shape, f"{time.time()-t0:.0f}s", flush=True)
