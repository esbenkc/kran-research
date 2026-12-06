"""Iris: weight-only forecast of the near-boundary fraction F on a Pythia token whose residual is dominated by ONE
dim k (the massive dim), in the LayerNorm limit.

h = M e_k + small  ->  (h - mean)/std = sqrt(d) e_k - 1/sqrt(d) 1 + O(small/M), so the LayerNorm output is
u = g * (sqrt(d) e_k - 1/sqrt(d)) + beta. The MLP pre-activation of row i is w_i.u + b_i, and
near(i) = |w_i.u + b_i| / (||w_i|| ||u||) < 0.5/sqrt(d)            (PREREG 2(3), identical formula).
Gate rows: mlp.dense_h_to_4h on post_attention_layernorm(u). Placebo rows: the query rows of
attention.query_key_value, view(heads, 3, head_dim)[:, 0], on input_layernorm(u).
A random direction gives P(|Z| < 0.5) = 0.383.
Usage: onehot_forecast_pythia.py <checkpoint file (.safetensors or .bin)> <k> [<k2> ...]"""
import sys, json
import numpy as np
import torch

path, ks = sys.argv[1], [int(x) for x in sys.argv[2:]]
if path.endswith(".safetensors"):
    from safetensors.torch import load_file
    sd = load_file(path)
else:
    sd = torch.load(path, map_location="cpu", weights_only=True)
sd = {k.removeprefix("gpt_neox."): v.double() for k, v in sd.items()}
L = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))


def onehot_u(g, beta, k, d):
    u = g * (-1.0 / np.sqrt(d)) + beta
    u[k] += g[k] * np.sqrt(d)
    return u


def frac(W, b, u, d):
    z = (W @ u + b).abs() / (W.norm(dim=1) * u.norm())
    return float((z < 0.5 / np.sqrt(d)).double().mean())


out = {}
for l in range(L):
    p = f"layers.{l}."
    W = sd[p + "mlp.dense_h_to_4h.weight"]; b = sd[p + "mlp.dense_h_to_4h.bias"]
    d = W.shape[1]
    qkv_w = sd[p + "attention.query_key_value.weight"]; qkv_b = sd[p + "attention.query_key_value.bias"]
    heads = d // 64
    Wq = qkv_w.view(heads, 3, 64, d)[:, 0].reshape(heads * 64, d); bq = qkv_b.view(heads, 3, 64)[:, 0].reshape(-1)
    g2, b2 = sd[p + "post_attention_layernorm.weight"], sd[p + "post_attention_layernorm.bias"]
    g1, b1 = sd[p + "input_layernorm.weight"], sd[p + "input_layernorm.bias"]
    row = {}
    for k in ks:
        row[k] = {"F_gate_onehot": frac(W, b, onehot_u(g2, b2, k, d), d),
                  "F_query_onehot": frac(Wq, bq, onehot_u(g1, b1, k, d), d)}
    out[l] = row
print(json.dumps(out, indent=1))
