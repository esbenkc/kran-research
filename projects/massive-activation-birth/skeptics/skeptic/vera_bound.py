"""Vera: weight-only upper bound on any residual coordinate in Olmicro (peri-norm).

Each sub-block writes post_norm(y) = w * y/rms(y); every |y_j/rms(y)| <= sqrt(d).
So after the embedding norm and K sub-blocks, |h_j| <= sqrt(d) * (|w_emb_j| + sum_k |w_k_j|).
Prints, per layer output, the channel with the largest bound and the bound / sqrt(d)."""
import sys, re, numpy as np
from safetensors import safe_open
p = sys.argv[1]
f = safe_open(p, "pt")
keys = list(f.keys())
d = 640; sq = np.sqrt(d)
w = {k: np.abs(f.get_tensor(k).float().numpy().astype(np.float64)) for k in keys if k.endswith("norm.weight") or "layernorm" in k}
emb = w["model.embed_norm.weight"]
acc = emb.copy()
print("embed_norm: max|w| %.3f median %.3f" % (emb.max(), np.median(emb)))
for l in range(10):
    for n in ["post_attention_layernorm", "post_feedforward_layernorm"]:
        acc = acc + w[f"model.layers.{l}.{n}.weight"]
    j = int(acc.argmax())
    print(f"after layer {l}: max bound channel {j}: sqrt(d)*{acc[j]:.2f} = {sq*acc[j]:.1f}; median-channel sum {np.median(acc):.2f}")
