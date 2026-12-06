"""Iris: weight-only forecast of the near-boundary fraction on a token whose MLP input is dominated by ONE
residual dim k (the massive dim). RMSNorm limit: x_hat -> sqrt(d) e_k, u = g * x_hat = sqrt(d) g_k e_k, so
cos(w_i, u) = sign(g_k) w_ik / ||w_i||  (gain and the activation size cancel). Olmicro has no bias, so
  F_onehot(layer) = mean_i 1[ |w_ik| / ||w_i|| < 0.5/sqrt(d) ]   (gate_proj rows; placebo: up_proj rows).
A random row gives P(|Z|<0.5) = 0.383. Boundary avoidance on outlier tokens needs column k of gate_proj to be
large relative to the row norm (2611.32585 Prop 3.1 condition |w_ik| > eta ||w_i,-k||).
Usage: onehot_forecast.py <model.safetensors> <k> [<k2> ...]   (torch CPU, reads 20 small tensors)."""
import sys, json, numpy as np
from safetensors import safe_open
path, ks = sys.argv[1], [int(x) for x in sys.argv[2:]]
out = {}
with safe_open(path, "pt") as f:
    keys = list(f.keys())
    gk = sorted(k for k in keys if k.endswith("mlp.gate_proj.weight"))
    for name in gk:
        l = int(name.split("layers.")[1].split(".")[0])
        W = f.get_tensor(name).double().numpy(); U = f.get_tensor(name.replace("gate_proj", "up_proj")).double().numpy()
        d = W.shape[1]; dl = 0.5 / np.sqrt(d)
        row = {}
        for k in ks:
            cg = np.abs(W[:, k]) / np.linalg.norm(W, axis=1); cu = np.abs(U[:, k]) / np.linalg.norm(U, axis=1)
            row[k] = {"F_gate_onehot": float((cg < dl).mean()), "F_up_onehot": float((cu < dl).mean()),
                      "median_sqrt_d_cos_gate": float(np.median(cg) * np.sqrt(d))}
        out[l] = row
print(json.dumps(out, indent=1))
