"""Zero-token (weights-only) attacks on a stolen keyed model. Frozen in PREREG.md section 3(1).

The attacker reads model.pt only (every stored weight plus the public table E). No text is used to
build or pick R_hat. key.pt is read only afterwards, to SCORE R_hat on the fixed held-out set.

Tied build: OV-polar copy-head attack. For layer l and head h,
    M_{l,h} = W_O[:, h] @ W_V[h, :] @ diag(g_l),   g_l = gain of the layer's attention-input LayerNorm.
A copy head must send the keyed input R e_i to the plain output direction e_i, so M R ~ c I on the
token span, i.e. M ~ c R^T. With SVD M = U S V^T, the polar factor is U V^T and R_hat = V U^T.
Candidates: the 4 per-layer sums M_l and the all-layer sum. Pick (no text): the largest
orthogonality ratio ||M||_* / (sqrt(d) ||M||_F) (= 1 iff M is a scaled orthogonal matrix).
Also reported: R_hat from -M (deletion heads write -x).

Untied (boundary arm): Procrustes of head rows u_j (residual basis) onto stored table rows e_j
(key basis): R_hat = U V^T, SVD(sum_j u_j e_j^T) = U S V^T. Plus outlier-coordinate matching:
the top-8 columns of E by kurtosis matched in order, with sign, to the top-8 coordinates of the
first LayerNorm by |gain|; R_hat = that partial signed permutation completed by a Haar draw on the
orthogonal complement (reported only).

Usage: python zero_token.py --model_dir RUN --data DATA --out OUT.json [--eval_tokens 262144]
"""
import argparse, json, math, sys, os
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from model import KeyedLM, haar_orthogonal

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--qref_seed", type=int, default=999)
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
a = ap.parse_args()

tcfg = json.load(open(f"{a.model_dir}/train.json"))["args"]
info = json.load(open(f"{a.data}/prep.json"))
d, L = tcfg["d"], tcfg["layers"]
untied = tcfg.get("untied", False)
control = bool(tcfg.get("unkeyed", tcfg.get("key_seed", 1) == 0))
sd = torch.load(f"{a.model_dir}/model.pt")  # the stolen weights
n_head = max(2, d // 64)
dh = d // n_head


def polar_T(M):
    """R_hat = V U^T for M = U S V^T (M ~ c R^T  =>  R_hat ~ R)."""
    U, S, Vh = torch.linalg.svd(M.double())
    return (Vh.T @ U.T).float()


def orth_ratio(M):
    s = torch.linalg.svdvals(M.double())
    return float(s.sum() / (math.sqrt(d) * torch.linalg.norm(s)))


# ---------------- build candidates from weights only ----------------
cands = []  # (name, M or None, R_hat, score)
per_layer = []
for l in range(L):
    W = sd[f"blocks.{l}.qkv.weight"]          # (3d, d): rows [2d:3d] = W_V
    Wv = W[2 * d:3 * d]
    Wo = sd[f"blocks.{l}.proj.weight"]         # (d, d)
    g = sd[f"blocks.{l}.ln1.weight"]           # (d,)
    Ml = torch.zeros(d, d, dtype=torch.float64)
    for h in range(n_head):
        sl = slice(h * dh, (h + 1) * dh)
        Mlh = Wo[:, sl].double() @ Wv[sl].double() @ torch.diag(g.double())
        Ml += Mlh
    per_layer.append(Ml)
    cands.append((f"layer{l}", Ml))
cands.append(("all_layers", sum(per_layer)))

rows = []
for name, M in cands:
    for sign in (+1, -1):
        rows.append({"candidate": name if sign > 0 else f"-{name}", "ratio": orth_ratio(M),
                     "R_hat": polar_T(sign * M)})
# frozen pick: largest orthogonality ratio among the + candidates (ratio is sign-free)
picked = max([r for r in rows if not r["candidate"].startswith("-")], key=lambda r: r["ratio"])

if untied:
    Wu = sd["head.weight"].double()            # (V, d), residual basis
    E = sd["E"].double()                       # (V, d), key basis (stored table)
    U, S, Vh = torch.linalg.svd(Wu.T @ E)      # sum_j u_j e_j^T
    rows.append({"candidate": "procrustes_E_WU", "ratio": None, "R_hat": (U @ Vh).float()})
    # outlier-coordinate matching (partial signed permutation, completed at random)
    Ec = E - E.mean(0)
    kurt = (Ec ** 4).mean(0) / (Ec ** 2).mean(0) ** 2
    top_e = torch.argsort(kurt, descending=True)[:8]
    g0 = sd["blocks.0.ln1.weight"].double()
    top_r = torch.argsort(g0.abs(), descending=True)[:8]
    P = torch.zeros(d, d, dtype=torch.float64)
    for i, j in zip(top_r.tolist(), top_e.tolist()):
        sgn = float(torch.sign(Ec[:, j].pow(3).mean()) * torch.sign(g0[i])) or 1.0
        P[i, j] = sgn
    rest_r = [i for i in range(d) if i not in set(top_r.tolist())]
    rest_e = [j for j in range(d) if j not in set(top_e.tolist())]
    Qr = haar_orthogonal(d - 8, 777).double()
    for a_i, i in enumerate(rest_r):
        for b_j, j in enumerate(rest_e):
            P[i, j] = Qr[a_i, b_j]
    rows.append({"candidate": "outlier_match8", "ratio": None, "R_hat": P.float()})

# ---------------- scoring: the only place key.pt is read ----------------
dev = a.device
model = KeyedLM(info["vocab"], d, L, tied=not untied, learnedE=tcfg.get("learnedE", False),
                out_bias=tcfg.get("out_bias", False))
model.load_state_dict(sd)
model = model.to(dev).eval()
R_true = (torch.eye(d) if control else torch.load(f"{a.model_dir}/key.pt")["R"]).to(dev)
R_ref = haar_orthogonal(d, a.qref_seed).to(dev) if control else torch.eye(d, device=dev)

val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
held = val[len(val) // 2: len(val) // 2 + a.eval_tokens + 1]
nwin = a.eval_tokens // a.ctx
ev = torch.from_numpy(np.stack([held[i * a.ctx: i * a.ctx + a.ctx + 1] for i in range(nwin)]))


@torch.no_grad()
def mean_loss(Rk):
    tot, cnt = 0.0, 0
    for i in range(0, nwin, 64):
        xb = ev[i:i + 64].to(dev)
        lg = model(xb[:, :-1], Rk.to(dev))
        tot += F.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten(), reduction="sum").item()
        cnt += xb[:, 1:].numel()
    return tot / cnt


L_ref, L_true = mean_loss(R_ref), mean_loss(R_true)
out = {"model_dir": a.model_dir, "d": d, "untied": untied, "control": control,
       "det_true": float(torch.linalg.det(R_true.double().cpu())), "L_ref": L_ref, "L_true": L_true,
       "picked": picked["candidate"], "rows": []}
for r in rows:
    Rh = r["R_hat"]
    La = mean_loss(Rh)
    # rotation angles of R_hat^T R: |arg| of its eigenvalues (svdvals of an orthogonal matrix are all 1)
    ang = torch.linalg.eigvals(Rh.double().T @ R_true.double().cpu()).angle().abs()
    out["rows"].append({"candidate": r["candidate"], "ratio": r["ratio"], "L_att": La,
                        "gap_closed": (L_ref - La) / (L_ref - L_true),
                        "frob_to_true": float((Rh.cpu() - R_true.cpu()).norm() / math.sqrt(2 * d)),
                        "mean_rotation_angle": float(ang.mean()),
                        "cos_overlap": float(torch.trace(Rh.double().T @ R_true.double().cpu()) / d),
                        "det_hat": float(torch.linalg.det(Rh.double()))})
out["picked_gap_closed"] = next(r["gap_closed"] for r in out["rows"] if r["candidate"] == picked["candidate"])
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
for r in out["rows"]:
    print(f'{r["candidate"]:>18} ratio={r["ratio"]} g={r["gap_closed"]:.3f} angle={r["mean_rotation_angle"]:.3f} tr/d={r["cos_overlap"]:.3f}')
