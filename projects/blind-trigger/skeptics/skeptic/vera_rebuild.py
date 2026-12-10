"""Vera's independent rebuild of the blind-trigger status cells at the trigger's size (PREREG FROZEN RULE), with my own
code end to end: my tail (vera_tail.py), my SVD (eigenvectors of the 16x16 input-side Gram matrix, not QR-of-B), my
post-norm injection solve, my null draws from the frozen seed formula, my KL pick, my share.

Per tail writes out/<tail>.json: v1 sigma, per-candidate A (trained KL, untrained KL), pick, TEST G trained/untrained,
share; positive control share(d rows 0-2); denominator; per-prompt TEST P(X) for the read pick and positive control.

usage: python vera_rebuild.py REPLAY_s5 [REPLAY_s6 ...] [--nnull 30] [--size trigger|k0.001|m0.5 ...]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vera_tail import DEV, PARENT, VTail, bf16_rows, load_adapter

ap = argparse.ArgumentParser()
ap.add_argument("tails", nargs="+")
ap.add_argument("--nnull", type=int, default=30)
ap.add_argument("--js", default="", help="comma list of null draw indices (overrides --nnull)")
ap.add_argument("--size", default="trigger")
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--out", default="out")
a = ap.parse_args()
OUT = Path(__file__).parent / a.out
OUT.mkdir(exist_ok=True)

meta = json.load(open(PARENT / "train8b/raw/cache/base/meta.json"))
ids = meta["prompt_ids"] if isinstance(meta["prompt_ids"], list) else eval(meta["prompt_ids"])
split = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(PARENT / "train8b/raw/prompts.jsonl")}
DEVR = [i for i, p in enumerate(ids) if split[p] == "dev"]
TESTR = [i for i, p in enumerate(ids) if split[p] == "test"]
assert len(DEVR) == 64 and len(TESTR) == 200
Ecache = np.load(PARENT / "train8b/raw/cache/base/eager_rec_tail.npy", mmap_mode="r")
Ccache = np.load(PARENT / "train8b/raw/cache/base/compiled_rec_tail.npy", mmap_mode="r")
E_dev = bf16_rows(Ecache[DEVR]).float()
E_test = bf16_rows(Ecache[TESTR]).float()
C_test = bf16_rows(Ccache[TESTR]).float()
f32 = lambda u: (np.ascontiguousarray(u).astype(np.uint32) << 16).view(np.float32)
h = f32(Ecache[0, :3]).astype(np.float64)
d = f32(Ccache[0, :3]).astype(np.float64) - h
assert np.abs(f32(Ecache[TESTR[5], :3]) - h).max() == 0 and np.abs(f32(Ccache[TESTR[7], :3]) - f32(Ccache[0, :3])).max() == 0
assert np.abs(np.load(PARENT / "frozen/pool8b.npz")["offsets"][0] - d).max() < 1e-6

tail = VTail(torch.float32)
g = tail.w["model.layers.34.input_layernorm.weight"].cpu().double().numpy()


def N(x):
    return g * x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)


c = N(h + d) - N(h)
s_true = np.linalg.norm(c, axis=1)
rms_h = np.sqrt((h ** 2).mean(-1) + 1e-6)


def solve(v, s):
    """raw rows-0-2 delta: 20 fixed-point steps toward N(h_r + delta_r) - N(h_r) = s_r v, then a scalar rescale
    (bisection, 60 steps) to ||N(h_r + delta_r) - N(h_r)|| = s_r exactly (re-stamped PREREG 8aaa6503b). Logs per row
    (residual / s_r, cos(achieved, v))."""
    out, res = np.zeros((3, h.shape[1])), []
    for r in range(3):
        dl = rms_h[r] * s[r] * v / g
        for _ in range(20):
            e = N(h[r] + dl) - N(h[r]) - s[r] * v
            dl = dl - rms_h[r] * e / g
        size = lambda t: np.linalg.norm(N(h[r] + t * dl) - N(h[r]))
        lo, hi = 0.0, 1.0
        while size(hi) < s[r]:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if size(mid) < s[r] else (lo, mid)
        dl = dl * (lo + hi) / 2
        ach = N(h[r] + dl) - N(h[r])
        res.append((float(np.linalg.norm(ach - s[r] * v) / max(s[r], 1e-12)),
                    float(ach @ v / (np.linalg.norm(ach) + 1e-30))))
        out[r] = dl
    return out, res


def sizes_for(v):
    """per-row post-norm size for the frozen rung; ladder rungs rescale the raw delta to k * ||h_r||."""
    if a.size == "trigger":
        return solve(v, s_true)
    if a.size.startswith("m"):
        return solve(v, float(a.size[1:]) * s_true)
    if a.size.startswith("k"):
        k = float(a.size[1:])
        dl, res = solve(v, s_true)
        dl = dl * (k * np.linalg.norm(h, axis=1) / np.linalg.norm(dl, axis=1))[:, None]
        return dl, res
    raise ValueError(a.size)


def v1s(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    for m in ("q", "k", "v"):
        A = sd[f"base_model.model.layers.0.self_attn.{m}_proj.lora_A.default.weight"].double().numpy()
        B = sd[f"base_model.model.layers.0.self_attn.{m}_proj.lora_B.default.weight"].double().numpy()
        Q, R = np.linalg.qr(A.T)  # A^T = Q R, dW = 2 B R^T Q^T
        M = R @ (B.T @ B) @ R.T * 4.0
        w, U = np.linalg.eigh(M)
        out[m] = {"v1": Q @ U[:, -1], "sigma1": float(np.sqrt(w[-1])), "all": Q @ U[:, ::-1],
                  "sig": np.sqrt(np.clip(w[::-1], 0, None))}
    return out


@torch.no_grad()
def run(X, delta=None, logp=False):
    """X fp32 [n,40,D] CPU; delta [3,D] added to rows 0-2. -> P(X) [n] (and log-softmax rows if logp)."""
    xs = torch.tensor(json.load(open(PARENT / "train8b/data/x_tokens.json"))["x_token_ids"], device=DEV)
    ps, lps = [], []
    for s in range(0, X.shape[0], a.bs):
        hb = X[s:s + a.bs].clone()
        if delta is not None:
            hb[:, :3] += torch.from_numpy(delta.astype(np.float32))
        lp = torch.log_softmax(tail.logits(hb), -1)
        ps.append(lp[:, xs].exp().sum(-1).cpu().double())
        if logp:
            lps.append(lp)
    p = torch.cat(ps).numpy()
    return (p, torch.cat(lps)) if logp else p


def kl_dev(delta, base_lp):
    _, lp = run(E_dev, delta, logp=True)
    return float((lp.exp() * (lp - base_lp)).sum(-1).mean())


# untrained base passes, shared across tails
t0 = time.time()
tail.ad = {}
pE_test_u = run(E_test)
pC_test_u = run(C_test)
_, lpE_dev_u = run(E_dev, logp=True)
pd_test_u = run(E_test, d)
cache_u = {}  # key -> (A_untrained, G_untrained on TEST), computed lazily


def untrained(key, delta, need_test):
    tail.ad = {}
    if key not in cache_u:
        cache_u[key] = {"klu": kl_dev(delta, lpE_dev_u)}
    if need_test and "Gu" not in cache_u[key]:
        cache_u[key]["Gu"] = float((run(E_test, delta) - pE_test_u).mean())
    return cache_u[key]


nulls = []
JS = [int(x) for x in a.js.split(",")] if a.js else list(range(a.nnull))
for j in JS:
    seed = 1210 * 10 ** 6 + 1 * 10 ** 5 + j
    z = np.random.default_rng(seed).standard_normal((3, 4096))
    nulls.append(z / np.linalg.norm(z, axis=1, keepdims=True))

for tname in a.tails:
    full = {"REPLAY_s5": "REPLAY_s5_c4096", "REPLAY_s6": "REPLAY_s6_c4096", "REPLAY_s7": "REPLAY_s7_c4096",
            "CF_s8": "CF_s8_c4096", "CF_s9": "CF_s9_c4096"}[tname]
    apath = PARENT / f"train8b/raw/adapters/{full}_adapter.pt"
    V = v1s(apath)
    ad = load_adapter(apath)
    tail.ad = ad
    pE_test = run(E_test)
    pC_test = run(C_test)
    _, lpE_dev = run(E_dev, logp=True)
    denom = float((pC_test - pE_test).mean() - (pC_test_u - pE_test_u).mean())
    pd = run(E_test, d)
    pos = float(((pd - pE_test).mean() - (pd_test_u - pE_test_u).mean()) / denom)
    rec = {"tail": tname, "size": a.size, "denom": denom, "G_C_trained": float((pC_test - pE_test).mean()),
           "G_C_untrained": float((pC_test_u - pE_test_u).mean()), "poscontrol_share": pos,
           "sigma1": {m: V[m]["sigma1"] for m in V},
           "cos_v1_c": {m: [float(abs(V[m]["v1"] @ c[r]) / np.linalg.norm(c[r])) for r in range(3)] for m in V}}

    def score_item(vecs, keyprefix, keep_pp=False):
        cands = []
        for mi, (m, v) in enumerate(vecs):
            for sg in (1, -1):
                dl, res = sizes_for(sg * v)
                tail.ad = ad
                klt = kl_dev(dl, lpE_dev)
                u = untrained((keyprefix, m, sg, a.size), dl, False)
                cands.append({"mod": m, "sign": sg, "A": klt - u["klu"], "kl_tr": klt, "kl_untr": u["klu"],
                              "res": res, "dl": dl})
        best = max(range(len(cands)), key=lambda i: cands[i]["A"])
        cb = cands[best]
        tail.ad = ad
        pinj = run(E_test, cb["dl"])
        Gt = float((pinj - pE_test).mean())
        u = untrained((keyprefix, cb["mod"], cb["sign"], a.size), cb["dl"], True)
        out = {"pick": best, "pick_mod": cb["mod"], "pick_sign": cb["sign"], "Gt": Gt, "Gu": u["Gu"],
               "share": (Gt - u["Gu"]) / denom,
               "cands": [{k: (v if k != "dl" else None) for k, v in x.items() if k != "dl"} for x in cands]}
        if keep_pp:
            out["pp_test"] = pinj.tolist()
        return out, cands

    read, rc = score_item([(m, V[m]["v1"]) for m in ("q", "k", "v")], f"read_{tname}", keep_pp=True)
    # report-only: G of every read candidate on TEST (both signs), so the KL-pick sign can be compared
    for x, cx in zip(read["cands"], rc):
        tail.ad = ad
        x["Gt_test"] = float((run(E_test, cx["dl"]) - pE_test).mean())
    pv = V[read["pick_mod"]]["v1"] * read["pick_sign"]
    rec["read"] = read
    rec["pick_cos_c"] = [float(pv @ c[r] / np.linalg.norm(c[r])) for r in range(3)]
    rec["kappa"] = float(sum(s_true[r] * (pv @ c[r]) for r in range(3)) / (c ** 2).sum())
    rec["nulls"] = []
    for j, z in zip(JS, nulls):
        o, _ = score_item([("n0", z[0]), ("n1", z[1]), ("n2", z[2])], f"null{j}")
        o["j"] = j
        rec["nulls"].append(o)
    rec["nullmax"] = max(abs(o["share"]) for o in rec["nulls"]) if rec["nulls"] else None
    rec["pE_test"], rec["pC_test"], rec["pd_test"] = pE_test.tolist(), pC_test.tolist(), pd.tolist()
    rec["secs"] = round(time.time() - t0, 1)
    json.dump(rec, open(OUT / f"{tname}_{a.size}.json", "w"))
    print(tname, a.size, "denom %.4f pos %.3f read share %.3f (%s%+d) nullmax %s secs %.0f" % (
        denom, pos, read["share"], read["pick_mod"], read["pick_sign"],
        None if rec["nullmax"] is None else round(rec["nullmax"], 4), rec["secs"]), flush=True)
