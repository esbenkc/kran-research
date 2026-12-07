"""Vera's own table-relearning attack (written from the plan text; build's attack code not read).

Attacker: holds every weight of a keyed model, but not the keyed input table K (V x d). The body and the tied output
head (public E, plus out_bias) stay frozen. The attacker learns a free input table T (init = public E) by Adam on
next-token loss over his first N public tokens. Score on held-out text:
    g = (L(E) - L(T)) / (L(E) - L(K))      floor = model fed the public table E, ceiling = the true keyed table K.
Null --shuffle: unigram-shuffle the attacker's N tokens (same counts, no order).
"""
import argparse, json, math, time
import numpy as np
import torch
import torch.nn.functional as F
from vera_model import VeraGPT, windows_from


def load_model(run_dir):
    sd = torch.load(f"{run_dir}/model.pt", map_location="cpu", weights_only=False)
    key = torch.load(f"{run_dir}/key.pt", map_location="cpu", weights_only=False)
    return sd, key


def keyed_table(sd, key):
    """True keyed input table K (V x d), from whatever the key file stores."""
    E = sd["E"].float()
    for name in ("T", "K", "table", "keyed_table", "KE"):
        if name in key and torch.is_tensor(key[name]) and key[name].shape == E.shape:
            return key[name].float()
    if "R" in key:
        return E @ key["R"].float().T
    raise KeyError(f"no keyed table in key file: {list(key)}")


def make_logits(m):
    sd = m.sd

    def f(tok, X):
        x = X[tok]
        B, T, d = x.shape
        for l in range(m.L):
            p = f"blocks.{l}."
            h = F.layer_norm(x, (d,), sd[p + "ln1.weight"], sd[p + "ln1.bias"])
            qkv = F.linear(h, sd[p + "qkv.weight"], sd[p + "qkv.bias"])
            q, k, v = qkv.split(d, -1)
            q = q.view(B, T, m.H, m.hd).transpose(1, 2)
            k = k.view(B, T, m.H, m.hd).transpose(1, 2)
            v = v.view(B, T, m.H, m.hd).transpose(1, 2)
            q, k = m._rope(q), m._rope(k)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).reshape(B, T, d)
            x = x + F.linear(a, sd[p + "proj.weight"], sd[p + "proj.bias"])
            h = F.layer_norm(x, (d,), sd[p + "ln2.weight"], sd[p + "ln2.bias"])
            x = x + F.linear(m._act(F.linear(h, sd[p + "fc.weight"], sd[p + "fc.bias"])),
                             sd[p + "out.weight"], sd[p + "out.bias"])
        h = F.layer_norm(x, (d,), sd["lnf.weight"], sd["lnf.bias"])
        lg = h @ sd["E"].T
        if m.out_bias is not None:
            lg = lg + m.out_bias
        return lg
    return f


def heldout_loss(fl, H, X, bs=32, per_token=False):
    out = []
    with torch.no_grad():
        for i in range(0, len(H), bs):
            w = torch.as_tensor(H[i:i + bs], dtype=torch.long)
            lg = fl(w[:, :-1], X)
            nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), w[:, 1:].reshape(-1), reduction="none")
            out.append(nll.view(w.shape[0], -1))
    L = torch.cat(out)
    return L if per_token else float(L.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--pool_start", type=int, default=0)
    p.add_argument("--heldout", required=True)
    p.add_argument("--heldout_start", type=int, required=True)
    p.add_argument("--heldout_windows", type=int, default=2048)  # 2048 x 128 = 262,144 tokens
    p.add_argument("--N", type=int, required=True)
    p.add_argument("--passes", type=float, default=5.0)
    p.add_argument("--min_steps", type=int, default=125)
    p.add_argument("--mult", type=float, default=1.0, help="m: 2 = convergence check (schedule stretched)")
    p.add_argument("--lr_rel", type=float, default=None, help="relative lr: absolute Adam lr = lr_rel/sqrt(d)")
    p.add_argument("--batch_windows", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--init_true_noise", type=float, default=-1.0, help="pos. control: init K + s*std(K)*noise")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    sd, key = load_model(a.model_dir)
    m = VeraGPT(sd, gelu="tanh", rope="half", device=a.device)
    fl = make_logits(m)
    E = m.sd["E"]
    K = keyed_table(sd, key).to(a.device)
    H = windows_from(a.heldout, a.heldout_windows, start=a.heldout_start)

    ctx = 128
    pool = np.fromfile(a.pool, dtype=np.uint16).astype(np.int64)[a.pool_start:a.pool_start + a.N + 1]
    if a.shuffle:
        body = pool[:-1].copy()
        rng.shuffle(body)
        pool = np.concatenate([body, pool[-1:]])
    L = min(ctx, a.N)
    nw = max(1, math.ceil(a.N / ctx))
    starts = [min(i * ctx, max(0, a.N - L)) for i in range(nw)]
    Wa = np.stack([pool[s:s + L + 1] for s in starts])
    n_seen = int((np.bincount(pool[:-1], minlength=E.shape[0]) > 0).sum())

    if a.init_true_noise >= 0:
        X = (K + a.init_true_noise * K.std() * torch.randn_like(K)).clone()
    else:
        X = E.clone()
    X0 = X.clone()
    X.requires_grad_(True)
    lr0 = a.lr if a.lr_rel is None else a.lr_rel / math.sqrt(E.shape[1])
    opt = torch.optim.Adam([X], lr=lr0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    steps = int(round(a.mult * max(a.min_steps, int(math.ceil(a.passes * a.N / (a.batch_windows * L))))))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm else
                                              0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, steps - warm))))
    t0 = time.time()
    for t in range(steps):
        idx = rng.choice(len(Wa), size=min(a.batch_windows, len(Wa)), replace=False)
        w = torch.as_tensor(Wa[idx], dtype=torch.long, device=a.device)
        lg = fl(w[:, :-1], X)
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), w[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    Xd = X.detach()
    LE = heldout_loss(fl, H, E)
    LK = heldout_loss(fl, H, K)
    LT = heldout_loss(fl, H, Xd)
    L0 = heldout_loss(fl, H, X0)
    g = (LE - LT) / (LE - LK)
    res = dict(model=a.model_dir, N=a.N, steps=steps, lr_abs=lr0, lr_rel=a.lr_rel, mult=a.mult, passes=a.passes, batch_windows=a.batch_windows,
               shuffle=a.shuffle, init_true_noise=a.init_true_noise, seed=a.seed, types_seen=n_seen,
               L_E=LE, L_K=LK, L_T=LT, L_init=L0, g=g, g_init=(LE - L0) / (LE - LK), sec=time.time() - t0)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
