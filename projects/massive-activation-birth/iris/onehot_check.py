"""Iris: test the one-hot forecast against Bruno's measured per-token near counts (Olmicro).
For the 8 top tokens (json top_tokens; top_res = their residual after each layer), per layer l:
  share_k(l-1) = h_k^2/||h||^2 of the residual entering layer l (output of layer l-1), the dominance condition;
  F_meas(l)    = near_counts[l, seq, pos] / n_rows_gate on those tokens;  F_other(l) = mean over all other tokens;
  F_fore(l)    = onehot forecast for dim k (iris/onehot_olmicro_series_k{k}.json).
Usage: onehot_check.py <step> <k>"""
import sys, json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
D = next(d for d in (os.path.join(H, "..", "data"), os.path.join(H, "..", "..", "kran-research", "projects", "massive-activation-birth", "data")) if os.path.isdir(d))
P = os.path.join(D, "olmicro")
step, k = int(sys.argv[1]), int(sys.argv[2])
j = json.load(open(os.path.join(P, f"stage1-step{step:07d}.json"))); a = np.load(os.path.join(P, f"stage1-step{step:07d}.npz"))
fore = json.load(open(os.path.join(H, f"onehot_olmicro_series_k{k}.json")))[str(step)]["F_gate_onehot"]
nrow = j["n_rows_gate"]; near = a["near_counts"].astype(float) / nrow; tr = a["top_res"]
toks = [(t["seq"], t["pos"]) for t in j["top_tokens"]]
mask = np.zeros(near.shape[1:], bool)
for s, p in toks: mask[s, p] = True
rows = []
for l in range(near.shape[0]):
    share = float(np.mean([tr[l - 1, i, k] ** 2 / (tr[l - 1, i] ** 2).sum() for i in range(len(toks))])) if l > 0 else None
    rows.append({"layer": l, "share_k_in": share, "F_top8": float(near[l][mask].mean()), "F_other": float(near[l][~mask].mean()), "F_fore": fore[l]})
    print(l, None if share is None else round(share, 3), round(rows[-1]["F_top8"], 3), round(rows[-1]["F_other"], 3), round(fore[l], 3))
print("top tokens:", j["top_tokens"][:8])
json.dump(rows, open(os.path.join(H, f"onehot_check_olmicro_{step}_k{k}.json"), "w"), indent=1)
