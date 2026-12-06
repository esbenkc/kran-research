"""Unpaired key-recovery attack on one stolen keyed model, for any key family.

Threat model (as in the parent, theory-1203 rotation-key attack.py): the attacker holds model.pt (every
stored weight and the public table E), the key FAMILY (keys.py; Kerckhoffs) and the first N tokens of public
text (first half of the TinyStories validation split). It never reads key.pt.

The attacker fits a keyed table T' = f_theta(E) by minimising next-token loss on its own N tokens, with the
model frozen. Families (--family):
  rot       theta = R in O(d), T' = E R^T. Riemannian Adam + polar retraction (the parent attack, verbatim).
  coupling  theta = (Q1, Q2 in O(d); A1, B1, A2, B2 free h x h), T' = coupling_apply(E, theta) with the
            public w, amp. Q's: Riemannian Adam; A, B: Adam.
  table     theta = T' (V x d) free: the key-agnostic attacker who relearns the input table. Adam.
  linear    theta = W (d x d) free + bias b, T' = E W^T + b: the best linear key (GL(d) baseline).
Restarts: K random starts (see START below); the attacker keeps the restart with the lowest loss on its OWN
N tokens. All (N, restart) attacks run batched, each group with its own theta and its own tokens.

Evaluation (after the loop; the only place key.pt is read): per-token held-out losses at T' = ref, the true
table and the attacker's pick; gap closed g = (L(ref) - L(T')) / (L(ref) - L(T_true)).
Keyed models: ref = the plain table E (the model run without the key). Unkeyed controls (key 'none'): the
stolen model's inputs are passed through a planted key of the same family (--plant_seed); ref = the planted
table, target = E.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from model import KeyedLM, forward_table, haar_orthogonal, public_table
from keys import coupling_apply, coupling_weights, make_key, pc_start

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--family", required=True, choices=["rot", "coupling", "table", "linear"])
ap.add_argument("--N", required=True, help="comma list of attacker token budgets")
ap.add_argument("--restarts", type=int, default=4)
ap.add_argument("--init", default="random", help="random | true_noise:<rel> (positive control: true theta + noise)")
ap.add_argument("--mult", default="1", help="step multiplier m (comma list; 2 = the 2x convergence check)")
ap.add_argument("--passes", type=float, default=5.0, help="protocol: S(N) = m * max(smin, ceil(passes * N / (seqs*ctx)))")
ap.add_argument("--smin", type=int, default=1000)
ap.add_argument("--warmup", type=float, default=0.05)
ap.add_argument("--seqs", type=int, default=4, help="windows per attack per step")
ap.add_argument("--ctx", type=int, default=128)
ap.add_argument("--lr", required=True, help="one lr or a comma list (calibration)")
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--eval_tokens", type=int, default=262144)
ap.add_argument("--eval_src", default="heldout", choices=["heldout", "public"],
                help="heldout = val second half (every headline score); public = public.bin (calibration only)")
ap.add_argument("--plant_kind", default=None, help="controls: kind of the planted key (default: the family's key kind)")
ap.add_argument("--plant_seed", type=int, default=999)
ap.add_argument("--restart_seed", type=int, default=0)
ap.add_argument("--log_every", type=int, default=100)
ap.add_argument("--samples", type=int, default=3)
ap.add_argument("--out", required=True)
ap.add_argument("--tag", default="main")
a = ap.parse_args()

dev = os.environ.get("DEV", "mps")
os.makedirs(a.out, exist_ok=True)
tcfg = json.load(open(f"{a.model_dir}/train.json"))["args"]
info = json.load(open(f"{a.data}/prep.json"))
V, d = info["vocab"], tcfg["d"]
h = d // 2
model = KeyedLM(V, d, tcfg["layers"], tied=not tcfg.get("untied", False), out_bias=tcfg.get("out_bias", False))
model.load_state_dict(torch.load(f"{a.model_dir}/model.pt"))
model = model.to(dev).eval()
for p in model.parameters():
    p.requires_grad_(False)
E = public_table(V, d)                       # public
Ed = E.to(dev)
# key kind the model was trained with: parent models (train.py) carry 'unkeyed'; ours carry 'key'
kind = tcfg.get("key", "none" if tcfg.get("unkeyed") else "rot")
control = kind == "none"
w_pub, amp_pub = tcfg.get("w", 4.0), tcfg.get("amp", 1.1)

val = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16).astype(np.int64)
half = len(val) // 2
pool_all = torch.from_numpy(val[:half])
held = val[half: half + a.eval_tokens + 1]
if a.eval_src == "public":  # calibration never touches the held-out set: last 20,000 train-shard stories, unused by training
    held = np.fromfile(f"{a.data}/public.bin", dtype=np.uint16).astype(np.int64)[: a.eval_tokens + 1]

Ns = [int(float(x)) for x in a.N.split(",")]
LRS = [float(x) for x in a.lr.split(",")]
MS = [int(x) for x in a.mult.split(",")]


def steps_for(N, m):
    """ONE protocol for every family: at least `passes` passes over the attacker's own N tokens, floor smin."""
    return m * max(a.smin, int(math.ceil(a.passes * N / (a.seqs * a.ctx))))


groups = [(N, r, lr, steps_for(N, m), m) for lr in LRS for m in MS for N in Ns for r in range(a.restarts)]
K = len(groups)


def windows(N):
    if N >= a.ctx + 1:
        n = (N - 1) // a.ctx
        return np.arange(n) * a.ctx, a.ctx + 1
    return np.array([0]), N


WIN = {N: windows(N) for N in Ns}
_perm, _ptr = {}, {}
# Common random numbers: each (N, restart) group has its OWN window stream, seeded by (restart_seed, N, restart)
# only, so the stream does not depend on lr, the step multiplier or which other groups share the run. A 2x run
# therefore sees the 1x run's minibatches as the prefix of its own stream.
_gens = {}


def gen_for(k):
    N, r = groups[k][0], groups[k][1]
    if (N, r) not in _gens or k not in _gens[(N, r)]:
        _gens.setdefault((N, r), {})[k] = np.random.default_rng([1000 + a.restart_seed, N, r])
    return _gens[(N, r)][k]


def next_windows(k, n):
    out = []
    while len(out) < a.seqs:
        if k not in _perm or _ptr[k] >= n:
            _perm[k] = gen_for(k).permutation(n); _ptr[k] = 0
        take = min(a.seqs - len(out), n - _ptr[k])
        out.extend(_perm[k][_ptr[k]:_ptr[k] + take].tolist()); _ptr[k] += take
    return np.array(out)


def make_batch(ks):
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


# ---------------- true / reference tables ----------------
key = None if control else torch.load(f"{a.model_dir}/key.pt")
if control:
    pk = a.plant_kind or {"rot": "rot", "coupling": "coupling", "table": "coupling", "linear": "coupling"}[a.family]  # SELECTION RULE #37446
    T_ref, plant = make_key(pk, d, a.plant_seed, E, w=w_pub, amp=amp_pub)
    T_true = E.clone()
else:
    T_ref = E.clone()
    T_true = key["T"] if "T" in key else E @ key["R"].T   # parent keys store only R
T_ref, T_true = T_ref.to(dev), T_true.to(dev)

# ---------------- parameterisation ----------------
ORTH = {"rot": ["R"], "coupling": ["Q1", "Q2"], "table": [], "linear": []}[a.family]


def table_of(th):
    """th: dict of (k, ...) tensors -> (k, V, d) tables. rot/coupling act on the public E (random restarts);
    table/linear start from the no-key table T_ref (E for keyed models, the planted table for controls)."""
    if a.family == "rot":
        return torch.einsum("vd,ked->kve", Ed, th["R"])
    if a.family == "coupling":
        return coupling_apply(Ed.unsqueeze(0), th["Q1"], th["Q2"], th["A1"], th["B1"], th["A2"], th["B2"], w_pub, amp_pub)
    if a.family == "table":
        return th["T"]
    if a.family == "linear":
        return torch.einsum("vd,ked->kve", T_ref, th["W"]) + th["b"][:, None, :]


def haar_start(seed):
    return haar_orthogonal(d, seed)


def true_theta():
    """The attacker-family parameters that reproduce the true table (positive control only)."""
    if a.family == "rot":
        return {"R": key["R"] if not control else torch.eye(d)}
    if a.family == "coupling":
        assert not control
        return {n: key[n] for n in ["Q1", "Q2", "A1", "B1", "A2", "B2"]}
    if a.family == "table":
        return {"T": T_true.cpu()}
    if a.family == "linear":
        X = torch.cat([T_ref.cpu().double(), torch.ones(V, 1, dtype=torch.float64)], 1)
        Wb = torch.linalg.lstsq(X, T_true.cpu().double()).solution
        return {"W": Wb[:d].T.float(), "b": Wb[d].float()}


def start_theta(r):
    """Restart r. random: fresh Haar rotations / Gaussian draws at the family's natural scale (never the key)."""
    s0 = 60000 + 97 * a.restart_seed + 10 * r
    if a.init == "random":
        if a.family == "rot":
            Q = haar_start(s0).double()
            if np.sign(torch.linalg.det(Q).item()) != (1.0 if r % 2 == 0 else -1.0):
                Q[:, 0] = -Q[:, 0]
            return {"R": Q.float()}
        if a.family == "coupling":
            A1, B1, A2, B2 = coupling_weights(d, 7000 + s0, amp_pub)
            return {"Q1": haar_start(s0 + 1), "Q2": haar_start(s0 + 2), "A1": A1, "B1": B1, "A2": A2, "B2": B2}
        if a.family == "table":
            return {"T": T_ref.cpu().clone()}               # key-agnostic: start at the no-key table (K = 1)
        if a.family == "linear":
            return {"W": torch.eye(d), "b": torch.zeros(d)}  # start at the no-key table (K = 1)
    if a.init.startswith("true_sigma:"):   # PREREG 2(5) positive control, table attack only
        assert a.family == "table"
        return {"T": pc_start(T_true.cpu(), float(a.init.split(":")[1]))}
    if a.init.startswith("true_noise:"):
        rel = float(a.init.split(":")[1])
        g = torch.Generator().manual_seed(s0 + 5)
        th = {k: v.clone().float() for k, v in true_theta().items()}
        for k in th:
            if k in ORTH:   # rotate by exp(eps Z), mean rotation angle = rel rad
                Z = torch.randn(d, d, generator=g, dtype=torch.float64); Z = (Z - Z.T) / math.sqrt(2)
                ang = torch.linalg.eigvals(Z).imag.abs().mean()
                th[k] = (th[k].double() @ torch.linalg.matrix_exp(rel / ang * Z)).float()
            else:           # relative Gaussian noise: ||noise|| = rel * ||theta||
                n = torch.randn(th[k].shape, generator=g)
                th[k] = th[k] + rel * th[k].norm() / n.norm() * n
        return th
    raise ValueError(a.init)


starts = [start_theta(r) for r in range(a.restarts)]
th = {n: torch.stack([starts[g[1]][n] for g in groups]).to(dev) for n in starts[0]}
mom = {n: torch.zeros_like(v) for n, v in th.items()}
vel = {n: torch.zeros_like(v) for n, v in th.items()}
eye = torch.eye(d, device=dev)
lr_base = torch.tensor([g[2] for g in groups])
# ONE lr convention for every family: lr = relative change per step. Euclidean params step lr * (natural entry
# scale) * Adam direction; O(d) params step R <- polar(R (I - (lr / sqrt(d)) U)), also a relative change ~lr.
h_ = d // 2
SCALE = {"T": d ** -0.5, "W": d ** -0.5, "b": d ** -0.5, "A1": 1.0, "A2": 1.0,
         "B1": math.sqrt(2.0 / (h_ * d)), "B2": math.sqrt(2.0 / (h_ * d)),
         "R": d ** -0.5, "Q1": d ** -0.5, "Q2": d ** -0.5}
S_k = torch.tensor([g[3] for g in groups])
S_max = int(S_k.max())
b1, b2, eps = 0.9, 0.999, 1e-8


def lr_at(step):
    S = S_k.double(); w = (a.warmup * S).clamp(min=1)
    lin = (step + 1) / w
    cos = 0.5 * (1 + torch.cos(np.pi * (step - w) / (S - w)))
    lr = torch.where(step < w, lin, cos).clamp(min=0) * lr_base
    return torch.where(step >= S, torch.zeros_like(lr), lr).float()


log = []
last = torch.zeros(K)
t0 = time.time()
for step in range(S_max):
    G = {n: torch.zeros_like(v) for n, v in th.items()}
    active = [k for k in range(K) if step < groups[k][3]]
    for c0 in range(0, len(active), a.chunk):
        ks = active[c0:c0 + a.chunk]
        x, y, msk = make_batch(ks)
        sub = {n: v[ks].clone().requires_grad_(True) for n, v in th.items()}
        lg = forward_table(model, x, table_of(sub))
        ce = F.cross_entropy(lg.flatten(0, 1), y.flatten(), reduction="none").view(len(ks), -1)
        mk = msk.view(len(ks), -1)
        per = (ce * mk).sum(1) / mk.sum(1)
        per.sum().backward()  # groups are independent
        for n in th:
            G[n][ks] = sub[n].grad
        last[ks] = per.detach().cpu()
    lr_k = lr_at(step).to(dev)
    act = torch.zeros(K, dtype=torch.bool); act[active] = True
    act = act.to(dev)
    for n in th:
        if n in ORTH:
            A = th[n].transpose(-1, -2) @ G[n]
            gr = 0.5 * (A - A.transpose(-1, -2))
        else:
            gr = G[n]
        mom[n] = b1 * mom[n] + (1 - b1) * gr
        vel[n] = b2 * vel[n] + (1 - b2) * gr * gr
        U = (mom[n] / (1 - b1 ** (step + 1))) / ((vel[n] / (1 - b2 ** (step + 1))).sqrt() + eps)
        shp = (K,) + (1,) * (th[n].dim() - 1)
        if n in ORTH:
            new = ns_polar(th[n] @ (eye - (lr_k.view(shp) * SCALE[n]) * U))
        else:
            new = th[n] - (lr_k.view(shp) * SCALE[n]) * U
        th[n] = torch.where(act.view(shp), new, th[n])
    if step % a.log_every == 0 or step == S_max - 1:
        orth = max([(th[n] @ th[n].transpose(-1, -2) - eye).abs().amax().item() for n in ORTH] or [0.0])
        log.append({"step": step, "minibatch_loss": last.tolist(), "orth_err": orth, "sec": time.time() - t0})
        print(json.dumps({"step": step, "orth": f"{orth:.1e}", "loss_med": round(float(last.median()), 3),
                          "sec": round(time.time() - t0, 1)}), flush=True)
attack_sec = time.time() - t0
for n in ORTH:
    th[n] = ns_polar(th[n].cpu().double(), 6).float().to(dev)


@torch.no_grad()
def table_k(k):
    return table_of({n: v[k:k + 1] for n, v in th.items()})[0]


@torch.no_grad()
def own_loss(Tk, N):
    st, L = WIN[N]
    wins = []
    for i in range(0, len(st), 64):
        xb = torch.stack([pool_all[s:s + L] for s in st[i:i + 64]]).to(dev)
        lg = forward_table(model, xb[:, :-1], Tk)
        ce = F.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten(), reduction="none").view(xb.shape[0], -1)
        wins.append(ce.mean(1).cpu())
    w = torch.cat(wins).numpy()
    return float(w.mean()), w


nwin = a.eval_tokens // a.ctx
ev = torch.from_numpy(np.stack([held[i * a.ctx: i * a.ctx + a.ctx + 1] for i in range(nwin)]))


@torch.no_grad()
def tok_losses(Tk):
    out = []
    for i in range(0, nwin, 64):
        xb = ev[i:min(nwin, i + 64)].to(dev)
        lg = forward_table(model, xb[:, :-1], Tk)
        out.append(F.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten(), reduction="none").cpu())
    return torch.cat(out).numpy().astype(np.float32)


def save_losses(name, l):
    np.save(f"{a.out}/win_{name}.npy", l.reshape(-1, a.ctx).mean(1).astype(np.float32))


own_pairs = []
for k in range(K):
    Tk = table_k(k)
    own_pairs.append(own_loss(Tk, groups[k][0]) if torch.isfinite(Tk).all() else (float("nan"), np.array([])))
own = [p[0] for p in own_pairs]
l_ref, l_true = tok_losses(T_ref), tok_losses(T_true)
L_ref, L_true = float(l_ref.mean()), float(l_true.mean())
save_losses("ref", l_ref); save_losses("true", l_true)
n_params = sum(v[0].numel() for v in th.values())
res = {"model_dir": a.model_dir, "args": vars(a), "d": d, "key_kind": kind, "control": control,
       "family": a.family, "family_params": n_params, "L_ref": L_ref, "L_true": L_true,
       "attack_sec": attack_sec, "cells": [], "restarts": []}
for k, (N, r, lr, S, m) in enumerate(groups):
    res["restarts"].append({"N": N, "restart": r, "lr": lr, "S": S, "mult": m, "own_loss": own[k], "finite": bool(np.isfinite(own[k]))})
picked = {}
for lr, m, N in [(lr, m, N) for lr in LRS for m in MS for N in Ns]:
    ks = [k for k, g in enumerate(groups) if g[0] == N and g[2] == lr and g[4] == m]
    S = groups[ks[0]][3]
    kb = min(ks, key=lambda k: own[k] if np.isfinite(own[k]) else float("inf"))
    picked[(lr, m, N)] = kb
    Tk = table_k(kb)
    l_A = tok_losses(Tk) if torch.isfinite(Tk).all() else np.full(nwin * a.ctx, np.nan, np.float32)
    sfx = (f"_lr{lr:g}" if len(LRS) > 1 else "") + (f"_m{m}" if len(MS) > 1 else "")
    save_losses(f"{a.tag}{sfx}_N{N}", l_A)
    np.save(f"{a.out}/own_{a.tag}{sfx}_N{N}.npy", own_pairs[kb][1].astype(np.float32))
    rel_err = float((Tk - T_true).norm() / T_true.norm())
    cell = {"N": N, "lr": lr, "S": S, "mult": m, "picked_restart": groups[kb][1], "own_loss": own[kb], "L_att": float(l_A.mean()),
            "gap_closed": (L_ref - float(l_A.mean())) / (L_ref - L_true), "table_rel_err": rel_err}
    res["cells"].append(cell)
    print(json.dumps(cell), flush=True)
torch.save({"theta_picked": {f"{lr:g}_{m}_{N}": {n: v[kb].cpu() for n, v in th.items()} for (lr, m, N), kb in picked.items()},
            "groups": groups}, f"{a.out}/theta_{a.tag}.pt")
res["log"] = log

if a.samples:
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(f"{a.data}/tokenizer.json")
    eos = info["eos"]
    docs, cur = [], []
    for t in held[:20000]:
        if t == eos:
            if cur:
                docs.append(cur)
            cur = []
        else:
            cur.append(int(t))
    prompts = [dd[:24] for dd in docs[1:1 + a.samples]]
    tabs = [("no key", T_ref)] + [(f"attacker N={N}", table_k(picked[(LRS[0], MS[0], N)])) for N in Ns] + [("true key", T_true)]
    out = []
    with torch.no_grad():
        for p in prompts:
            for name, Tk in tabs:
                if not torch.isfinite(Tk).all():
                    continue
                x = torch.tensor([p], device=dev)
                for _ in range(40):
                    nxt = forward_table(model, x[:, -a.ctx:], Tk)[0, -1].argmax()
                    x = torch.cat([x, nxt.view(1, 1)], 1)
                out.append({"prompt": tk.decode(p), "key": name, "text": tk.decode(x[0, len(p):].tolist())})
    res["samples"] = out
json.dump(res, open(f"{a.out}/attack_{a.tag}.json", "w"), indent=1)
