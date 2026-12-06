"""Unpaired key-recovery attack on one stolen keyed model.

Threat model: the attacker holds model.pt (every stored weight and the public table E) and the
first N tokens of public text (the first half of the TinyStories validation split, disjoint from
training text and from the held-out set). It never reads key.pt.

Attack: minimise next-token loss on its own N tokens over R' in O(d) by Riemannian Adam.
The Euclidean gradient G = dL/dR' is pulled back to the Lie algebra (skew matrices):
A = skew(R'^T G). Adam runs on the entries of A; the step is R' <- polar(R' (I - lr U)),
with the polar factor from 3 Newton-Schulz iterations (matmuls only, keeps R' orthogonal).
Restarts: --restarts Haar-random starts, half with det +1 and half with det -1 (Riemannian
descent never leaves its det component). The attacker keeps the restart with the lowest loss
on its OWN N tokens (never on held-out text).

All (N, restart) attacks run batched: group k of the batch uses its own R'_k and its own tokens.

Evaluation (after the loop; the only place key.pt is read): per-token losses on the fixed
held-out set (second half of the validation split, first --eval_tokens tokens) at R'=ref,
R'=R_true and the attacker's pick. gap closed g = (L(ref) - L(R')) / (L(ref) - L(R_true)).
Keyed models: ref = I. Unkeyed control (key_seed 0, R_true = I): the stolen model's inputs are
rotated by a fixed Haar Q_ref (seed --qref_seed); ref = Q_ref, target = I.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, haar_orthogonal

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--N", required=True, help="comma list of attacker token budgets")
ap.add_argument("--restarts", type=int, default=4)
ap.add_argument("--init", default="haar", help="haar | true_noise:<mean principal angle, rad>")
ap.add_argument("--steps", required=True, help="schedule length S, or a comma list (calibration)")
ap.add_argument("--warmup", type=float, default=0.05, help="fraction of S with linear warmup; then cosine decay to 0")
ap.add_argument("--seqs", type=int, default=4, help="windows per attack per step")
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--lr", required=True, help="one lr, or a comma list (calibration: groups = lr x N x restart)")
ap.add_argument("--chunk", type=int, default=16, help="attack groups per forward chunk (memory only)")
ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--qref_seed", type=int, default=999)
ap.add_argument("--restart_seed", type=int, default=0)
ap.add_argument("--log_every", type=int, default=100)
ap.add_argument("--full_tokens", action="store_true", help="also save per-token held-out losses")
ap.add_argument("--samples", type=int, default=3, help="greedy continuations for Figure 1 (0 = off)")
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="main")
a = ap.parse_args()

dev = "mps"
os.makedirs(a.out, exist_ok=True)
tcfg = json.load(open(f"{a.model_dir}/train.json"))["args"]
info = json.load(open(f"{a.data}/prep.json"))
d = tcfg["d"]
model = KeyedLM(info["vocab"], d, tcfg["layers"], tied=not tcfg.get("untied", False), learnedE=tcfg.get("learnedE", False), out_bias=tcfg.get("out_bias", False))
model.load_state_dict(torch.load(f"{a.model_dir}/model.pt"))
model = model.to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
control = tcfg["unkeyed"]

val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
half = len(val) // 2
pool_all = torch.from_numpy(val[:half])            # attacker's public text
held = val[half: half + a.eval_tokens + 1]         # fixed held-out set

Ns = [int(float(x)) for x in a.N.split(",")]
R_RESTARTS = a.restarts
LRS = [float(x) for x in a.lr.split(",")]
SS = [int(x) for x in a.steps.split(",")]
groups = [(N, r, lr, S) for lr in LRS for S in SS for N in Ns for r in range(R_RESTARTS)]  # k -> (N, restart, lr, S)
K = len(groups)


def windows(N):
    """Non-overlapping windows inside the first N pool tokens: (starts, length incl. target)."""
    if N >= a.ctx + 1:
        n = (N - 1) // a.ctx
        return np.arange(n) * a.ctx, a.ctx + 1
    return np.array([0]), N


WIN = {N: windows(N) for N in Ns}


_perm, _ptr = {}, {}


def next_windows(k, n):
    """a.seqs window indices for group k: walk a random permutation of its n windows (epochs, no
    replacement inside an epoch), so a group with n <= seqs sees all its windows every step."""
    out = []
    while len(out) < a.seqs:
        if k not in _perm or _ptr[k] >= n:
            _perm[k] = gen.permutation(n); _ptr[k] = 0
        take = min(a.seqs - len(out), n - _ptr[k])
        out.extend(_perm[k][_ptr[k]:_ptr[k] + take].tolist()); _ptr[k] += take
    return np.array(out)


def make_batch(gen, ks):
    """For groups ks: (len(ks)*seqs, ctx) inputs, targets, loss mask (pads a short window at the END,
    which a causal model never attends to from the scored positions)."""
    X = torch.zeros(len(ks) * a.seqs, a.ctx + 1, dtype=torch.long)
    M = torch.zeros(len(ks) * a.seqs, a.ctx)
    for j, k in enumerate(ks):
        st, L = WIN[groups[k][0]]
        pick = next_windows(k, len(st))
        for i, s in enumerate(st[pick]):
            X[j * a.seqs + i, :L] = pool_all[s:s + L]
            M[j * a.seqs + i, :L - 1] = 1
    return X[:, :-1].to(dev), X[:, 1:].to(dev), M.to(dev)


def ns_polar(X, iters=3):
    for _ in range(iters):
        X = 1.5 * X - 0.5 * X @ X.transpose(-1, -2) @ X
    return X


def skew_noise(seed, n):
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(n, d, d, generator=g, dtype=torch.float64)
    return (Z - Z.transpose(-1, -2)) / np.sqrt(2)


eye = torch.eye(d, device=dev)
key = torch.load(f"{a.model_dir}/key.pt") if not control else None  # used ONLY by the positive-control init, ckpt() (calibration) and the final scoring
# ---- starts ----
if a.init == "haar":
    starts = []
    for r in range(R_RESTARTS):
        Q = haar_orthogonal(d, 50000 + 97 * a.restart_seed + r).double()
        want = 1.0 if r % 2 == 0 else -1.0  # restarts alternate det +1 / det -1
        if np.sign(torch.linalg.det(Q).item()) != want:
            Q[:, 0] = -Q[:, 0]
        starts.append(Q.float())
    R = torch.stack([starts[g[1]] for g in groups]).to(dev)
elif a.init.startswith("true_noise:"):
    # POSITIVE CONTROL: start at R_true expm(eps Z); eps set so the mean principal angle is ~theta.
    theta = float(a.init.split(":")[1])
    Rt64 = (torch.eye(d) if control else key["R"]).double()
    Z = skew_noise(7 + a.restart_seed, R_RESTARTS)
    # eigenvalues of eps*Z are +-i*angles; scale so the mean |angle| = theta
    ang = torch.linalg.eigvals(Z).imag.abs().mean(-1)
    S = torch.linalg.matrix_exp((theta / ang)[:, None, None] * Z)
    starts = [(Rt64 @ S[r]).float() for r in range(R_RESTARTS)]
    R = torch.stack([starts[g[1]] for g in groups]).to(dev)
else:
    raise ValueError(a.init)
R0 = R.clone()

# ---- evaluator (held-out set): used only AFTER the attack loop.
nwin = a.eval_tokens // a.ctx
ev = torch.from_numpy(np.stack([held[i * a.ctx: i * a.ctx + a.ctx + 1] for i in range(nwin)]))
R_true = (torch.eye(d) if control else key["R"]).to(dev)
R_ref = haar_orthogonal(d, a.qref_seed).to(dev) if control else eye


@torch.no_grad()
def tok_losses(Rk, nw=None):
    nw = nw or nwin
    out = []
    for i in range(0, nw, 64):
        xb = ev[i:min(nw, i + 64)].to(dev)
        lg = model(xb[:, :-1], Rk)
        out.append(F.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten(), reduction="none").cpu())
    return torch.cat(out).numpy().astype(np.float32)


def mean_angle(Ra, Rb):
    """mean |rotation angle| of Ra^T Rb (eigenvalues e^{+-i theta}); 0 = same key."""
    M_ = (Ra.T @ Rb).cpu().double()
    if not torch.isfinite(M_).all():  # a diverged attack (NaN key) has no angle
        return float("nan")
    ev_ = torch.linalg.eigvals(M_)
    return float(torch.angle(ev_).abs().mean())


calib = []  # (kept empty: per-S calibration scores come from the final cells)


m = torch.zeros_like(R); v = torch.zeros_like(R)
lr_base = torch.tensor([g[2] for g in groups])
S_k = torch.tensor([g[3] for g in groups])
S_max = int(S_k.max())
ema = torch.full((K,), float("nan"))
b1, b2, eps = 0.9, 0.999, 1e-8
gen = np.random.default_rng(1000 + a.restart_seed)
log = []
t0 = time.time()
last = torch.zeros(K)
def lr_at(step):
    """per-group lr: linear warmup over warmup*S steps, then cosine decay to 0 at step S; 0 after S."""
    S = S_k.double(); w = (a.warmup * S).clamp(min=1)
    lin = (step + 1) / w
    cos = 0.5 * (1 + torch.cos(np.pi * (step - w) / (S - w)))
    lr = torch.where(step < w, lin, cos).clamp(min=0) * lr_base
    return torch.where(step >= S, torch.zeros_like(lr), lr).float()


for step in range(S_max):
    G = torch.zeros_like(R)
    active = [k for k in range(K) if step < groups[k][3]]
    for c0 in range(0, len(active), a.chunk):
        ks = active[c0:c0 + a.chunk]
        x, y, msk = make_batch(gen, ks)
        Rg = R[ks].clone().requires_grad_(True)
        lg = model(x, Rg)
        ce = F.cross_entropy(lg.flatten(0, 1), y.flatten(), reduction="none").view(len(ks), -1)
        mk = msk.view(len(ks), -1)
        per = (ce * mk).sum(1) / mk.sum(1)
        per.sum().backward()  # groups are independent: each R'_k gets only its own gradient
        G[ks] = Rg.grad
        last[ks] = per.detach().cpu()
    A = R.transpose(-1, -2) @ G
    A = 0.5 * (A - A.transpose(-1, -2))
    m = b1 * m + (1 - b1) * A
    v = b2 * v + (1 - b2) * A * A
    U = (m / (1 - b1 ** (step + 1))) / ((v / (1 - b2 ** (step + 1))).sqrt() + eps)
    lr_k = lr_at(step).to(dev)[:, None, None]
    act = torch.zeros(K, dtype=torch.bool); act[active] = True
    R = torch.where(act.to(dev)[:, None, None], ns_polar(R @ (eye - lr_k * U)), R)
    ema = torch.where(torch.isnan(ema), last, 0.95 * ema + 0.05 * last)
    if step % a.log_every == 0 or step == S_max - 1:
        orth = (R @ R.transpose(-1, -2) - eye).abs().amax().item()
        log.append({"step": step, "minibatch_loss": last.tolist(), "orth_err": orth, "sec": time.time() - t0})
        print(json.dumps({"step": step, "orth": f"{orth:.1e}", "sec": round(time.time() - t0, 1)}), flush=True)
attack_sec = time.time() - t0
R = ns_polar(R.cpu().double(), 6).float().to(dev)


@torch.no_grad()
def own_loss(k):
    """Attacker-observable: mean loss of R'_k over ALL its own N tokens (used to pick the restart)."""
    N = groups[k][0]
    st, L = WIN[N]
    wins = []
    for i in range(0, len(st), 64):
        xb = torch.stack([pool_all[s:s + L] for s in st[i:i + 64]]).to(dev)
        lg = model(xb[:, :-1], R[k])
        ce = F.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten(), reduction="none").view(xb.shape[0], -1)
        wins.append(ce.mean(1).cpu())
    w = torch.cat(wins).numpy()
    return float(w.mean()), w  # every window has the same length, so the mean of window means = token mean


own_pairs = [own_loss(k) for k in range(K)]
own = [p[0] for p in own_pairs]

# ---------------- evaluation: held-out scoring with the true key ----------------
l_ref, l_true = tok_losses(R_ref), tok_losses(R_true)
L_ref, L_true = float(l_ref.mean()), float(l_true.mean())
def save_losses(name, l):
    """per-window (128-token) mean held-out losses, float32; per-token float16 only with --full_tokens"""
    np.save(f"{a.out}/win_{name}.npy", l.reshape(nwin, a.ctx).mean(1).astype(np.float32))
    if a.full_tokens:
        np.save(f"{a.out}/tok_{name}.npy", l.astype(np.float16))


save_losses("ref", l_ref)
save_losses("true", l_true)
res = {"model_dir": a.model_dir, "args": vars(a), "d": d, "control": control,
       "det_true": float(torch.linalg.det(R_true.cpu().double())),
       "det_ref": float(torch.linalg.det(R_ref.cpu().double())),
       "L_ref": L_ref, "L_true": L_true, "attack_sec": attack_sec, "cells": [], "restarts": [], "calib": calib}
picked = {}
for k, (N, r, lr, S) in enumerate(groups):
    res["restarts"].append({"N": N, "restart": r, "lr": lr, "S": S, "own_loss": own[k],
                            "det_start": float(np.sign(torch.linalg.det(R0[k].cpu().double()).item())),
                            "finite": bool(torch.isfinite(R[k]).all()),
                            "frob_to_true": float((R[k] - R_true).norm() / np.sqrt(2 * d))})
for lr, S, N in [(lr, S, N) for lr in LRS for S in SS for N in Ns]:
        ks = [k for k, g in enumerate(groups) if g[0] == N and g[2] == lr and g[3] == S]
        kb = min(ks, key=lambda k: own[k] if np.isfinite(own[k]) else float("inf"))  # NaN (diverged) never wins
        picked[(lr, S, N)] = kb
        l_A = tok_losses(R[kb])
        sfx = (f"_lr{lr:g}" if len(LRS) > 1 else "") + (f"_S{S}" if len(SS) > 1 else "")
        save_losses(f"{a.tag}{sfx}_N{N}", l_A)
        np.save(f"{a.out}/own_{a.tag}{sfx}_N{N}.npy", own_pairs[kb][1].astype(np.float32))
        cell = {"N": N, "lr": lr, "S": S, "picked_restart": groups[kb][1], "own_loss": own[kb], "L_att": float(l_A.mean()),
                "gap_closed": (L_ref - float(l_A.mean())) / (L_ref - L_true),
                "frob_to_true": float((R[kb] - R_true).norm() / np.sqrt(2 * d)),
                "mean_angle_to_true": mean_angle(R[kb], R_true),
                "det_att": float(torch.linalg.det(R[kb].cpu().double())) if torch.isfinite(R[kb]).all() else float("nan")}
        res["cells"].append(cell)
        print(json.dumps(cell), flush=True)
torch.save({"R_att": {f"{lr:g}_{S}_{N}": R[kb].cpu() for (lr, S, N), kb in picked.items()}, "R_all": R.cpu(),
            "groups": groups, "R_true": R_true.cpu(), "R_ref": R_ref.cpu()}, f"{a.out}/R_{a.tag}.pt")
res["log"] = log

# ---------------- greedy samples for Figure 1 ----------------
if a.samples:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f"{a.data}/tokenizer.json")
    eos = info["eos"]
    docs, cur = [], []
    for t in held[: 20000]:
        if t == eos:
            if cur:
                docs.append(cur)
            cur = []
        else:
            cur.append(int(t))
    prompts = [dd[:24] for dd in docs[1:1 + a.samples]]  # docs[0] may start mid-story
    keys = [("no key", R_ref)] + [(f"attacker N={N}", R[picked[(LRS[0], SS[0], N)]]) for N in Ns] + [("true key", R_true)]
    out = []
    with torch.no_grad():
        for p in prompts:
            for name, Rk in keys:
                x = torch.tensor([p], device=dev)
                for _ in range(40):
                    nxt = model(x[:, -a.ctx:], Rk)[0, -1].argmax()
                    x = torch.cat([x, nxt.view(1, 1)], 1)
                out.append({"prompt": tk.decode(p), "key": name, "text": tk.decode(x[0, len(p):].tolist())})
    res["samples"] = out
json.dump(res, open(f"{a.out}/attack_{a.tag}.json", "w"), indent=1)
