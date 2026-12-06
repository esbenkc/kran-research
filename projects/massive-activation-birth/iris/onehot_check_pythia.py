"""Iris: one-hot forecast vs measurement on Pythia (weights from the kept checkpoint, counts from Bruno's npz).
Per layer l: share_k = h_k^2/||h - mean(h)||^2 of the residual entering layer l on the top-8 tokens (top_res of
layer l-1; LayerNorm subtracts the mean); F_top8 = measured near fraction on those tokens; F_other = all other
tokens; F_fore = pythia_onehot(...) for dim k; P_top8 / P_fore the same for the placebo (query rows).
Usage: onehot_check_pythia.py <seed> <step> <k>"""
import sys, os, json, numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from onehot_lib import pythia_onehot
seed, step, k = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
D = next(d for d in (os.path.join(H, "..", "data"), os.path.join(H, "..", "..", "kran-research", "projects", "massive-activation-birth", "data")) if os.path.isdir(d))
P = os.path.join(D, f"pythia-seed{seed}")
j = json.load(open(os.path.join(P, f"step{step}.json"))); a = np.load(os.path.join(P, f"step{step}.npz"))
ck = os.path.join(os.environ.get("CKPTS", os.path.join(H, "..", "ckpts")), f"pythia-seed{seed}", f"step{step}")
f = [x for x in os.listdir(ck) if x.endswith((".bin", ".safetensors"))][0]
if f.endswith(".bin"):
    sd = torch.load(os.path.join(ck, f), map_location="cpu", weights_only=True)
else:
    from safetensors.torch import load_file; sd = load_file(os.path.join(ck, f))
sd = {kk.removeprefix("gpt_neox."): v for kk, v in sd.items()}
ng, npl = j["n_rows_gate"], j.get("n_rows_placebo", 768)
near = a["near_counts"].astype(float) / ng; nearp = a["near_counts_placebo"].astype(float) / npl; tr = a["top_res"].astype(float)
toks = [(t["seq"], t["pos"]) for t in j["top_tokens"]]
mask = np.zeros(near.shape[1:], bool)
for s, p in toks: mask[s, p] = True
rows = []
print("layer share_k F_top8 F_other F_fore | P_top8 P_other P_fore")
for l in range(near.shape[0]):
    p = f"layers.{l}."
    fg, fq = pythia_onehot(sd[p + "mlp.dense_h_to_4h.weight"], sd[p + "mlp.dense_h_to_4h.bias"], sd[p + "post_attention_layernorm.weight"],
                           sd[p + "post_attention_layernorm.bias"], sd[p + "attention.query_key_value.weight"], sd[p + "attention.query_key_value.bias"],
                           sd[p + "input_layernorm.weight"], sd[p + "input_layernorm.bias"], k)
    sh = None
    if l > 0:
        c = tr[l - 1] - tr[l - 1].mean(1, keepdims=True)
        sh = float(np.mean(c[:, k] ** 2 / (c ** 2).sum(1)))
    r = {"layer": l, "share_k_in": sh, "F_top8": float(near[l][mask].mean()), "F_other": float(near[l][~mask].mean()), "F_fore": fg,
         "P_top8": float(nearp[l][mask].mean()), "P_other": float(nearp[l][~mask].mean()), "P_fore": fq}
    rows.append(r)
    print(l, None if sh is None else round(sh, 3), *[round(r[x], 3) for x in ("F_top8", "F_other", "F_fore", "P_top8", "P_other", "P_fore")])
json.dump({"seed": seed, "step": step, "k": k, "top_tokens": j["top_tokens"], "rows": rows},
          open(os.path.join(H, f"onehot_check_pythia_s{seed}_{step}_k{k}.json"), "w"), indent=1)
