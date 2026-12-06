"""Iris: the key is identifiable only up to one reflection. Every read of the residual stream goes through a
LayerNorm, which first subtracts the mean over coordinates, i.e. projects out u = 1/sqrt(d) (Brody, Alon, Yahav,
arXiv 2305.02582). So with H = I - 2 u u^T, the keys R and H R (det of opposite sign) give the same logits exactly.
Usage: python reflection_symmetry.py MODEL_DIR VAL_BIN"""
import sys, os, json, math, torch, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from model import KeyedLM
M, V = sys.argv[1], sys.argv[2]
t = json.load(open(M + "/train.json"))["args"]; d = t["d"]
m = KeyedLM(4096, d, t["layers"], tied=not t.get("untied", False), learnedE=t.get("learnedE", False),
            out_bias=t.get("out_bias", False))
m.load_state_dict(torch.load(M + "/model.pt")); m.eval()
R = torch.load(M + "/key.pt")["R"]
u = torch.ones(d, 1) / math.sqrt(d); H = torch.eye(d) - 2 * u @ u.T
val = np.fromfile(V, dtype=np.uint16).astype(np.int64)
held = val[len(val) // 2: len(val) // 2 + 16 * 129]
x = torch.from_numpy(held.reshape(16, 129))
out = {}
with torch.no_grad():
    for name, K in [("R", R), ("H R", H @ R), ("R H", R @ H)]:
        lg = m(x[:, :-1], K)
        out[name] = {"det": torch.linalg.det(K.double()).item(),
                     "loss": torch.nn.functional.cross_entropy(lg.flatten(0, 1), x[:, 1:].flatten()).item()}
    out["max_abs_logit_diff_R_vs_HR"] = (m(x[:, :-1], R) - m(x[:, :-1], H @ R)).abs().max().item()
print(json.dumps(out, indent=1))
