"""Zeroing row at the end checkpoint (PREREG 2(7); Bruno). No status weight.

Massive dims K = the top-k (k = 6, as 2611.32585 Table 1) dims by mean |h| over the batch at the output of layer l0,
l0 = the first layer whose R exceeds 100 at the end checkpoint (R from data/<series>/<end rev>.json; if no layer
exceeds 100, the layer with the largest R). Edits at the output of l0 and of every later layer:
  zero        h[:, :, K] = 0
  rms_matched h[:, :, K] = sign(h_K) * sqrt(mean_K h_K^2)   (the token's rms is unchanged; energy spread over K)
  mean        h[:, :, K] = mean over all batch tokens of h[:, :, K] at that layer (Sun et al. 2402.17762)
  random      zero 100 random k-dim sets drawn from the other dims (numpy default_rng(0))
For each edit: F (gate) and P (placebo) over all layers, over layers > l0, on all tokens and on the outlier tokens
(tokens whose max |h| over layers exceeds 100 x the layer median in the unedited run) and the other tokens.

usage: python zeroing.py --series pythia-seed1 --ckpt PATH [--nrand 100]
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

import ma


@torch.no_grad()
def f_only(arch, ids, edit=None, l0=None, chunk=8):
    """Per-token near counts (gate, placebo) per layer, with an optional residual edit at layers >= l0."""
    nl = len(arch.blocks)
    wn = [lin.weight.norm(dim=1) for lin in arch.mlp_in]
    sel = arch.plc_rows.to(ma.DEV) if arch.plc_rows is not None else None
    pwn = [(lin.weight if sel is None else lin.weight[sel]).norm(dim=1) for lin in arch.plc_in]
    d = arch.mlp_in[0].weight.shape[1]
    delta = 0.5 / math.sqrt(d)
    N, S = ids.shape
    near = np.zeros((nl, N, S), np.int32)
    near_p = np.zeros((nl, N, S), np.int32)
    cur = {}

    def cnt(x, z, rn):
        return ((z.abs() / (rn * x.norm(dim=-1, keepdim=True).clamp_min(1e-30))) < delta).sum(-1).cpu().numpy()

    def g_hook(l):
        def h(mod, inp, out):
            cur[("g", l)] = cnt(inp[0].float(), out.float(), wn[l])
        return h

    def p_hook(l):
        def h(mod, inp, out):
            z = out.float()
            if sel is not None:
                z = z[..., sel]
            cur[("p", l)] = cnt(inp[0].float(), z, pwn[l])
        return h

    def e_hook(l):
        def h(mod, inp, out):
            o = out[0] if isinstance(out, tuple) else out
            o2 = edit(o, l)
            return (o2,) + tuple(out[1:]) if isinstance(out, tuple) else o2
        return h

    hs = [lin.register_forward_hook(g_hook(l)) for l, lin in enumerate(arch.mlp_in)]
    hs += [lin.register_forward_hook(p_hook(l)) for l, lin in enumerate(arch.plc_in)]
    if edit is not None:
        hs += [arch.blocks[l].register_forward_hook(e_hook(l)) for l in range(l0, nl)]
    try:
        for s in range(0, N, chunk):
            cur.clear()
            arch.m(input_ids=ids[s:s + chunk].to(ma.DEV), use_cache=False, logits_to_keep=1)
            for l in range(nl):
                near[l, s:s + chunk] = cur[("g", l)]
                near_p[l, s:s + chunk] = cur[("p", l)]
    finally:
        for h in hs:
            h.remove()
    return near, near_p


def summarize(near, near_p, nrow, nrow_p, l0, out_tok):
    def f(a, n, layers, mask):
        sub = a[layers][:, mask] if mask is not None else a[layers].reshape(len(layers), -1)
        return float(sub.mean() / n) if sub.size else None
    nl = near.shape[0]
    allL, after = list(range(nl)), list(range(l0 + 1, nl))
    r = {}
    for nm, a, n in (("F", near, nrow), ("P", near_p, nrow_p)):
        r[nm + "_all"] = f(a, n, allL, None)
        r[nm + "_after"] = f(a, n, after, None)
        r[nm + "_after_outlier"] = f(a, n, after, out_tok) if out_tok.any() else None
        r[nm + "_after_other"] = f(a, n, after, ~out_tok)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--nrand", type=int, default=100)
    ap.add_argument("--k", type=int, default=6)
    a = ap.parse_args()
    kind = "olmicro" if a.series == "olmicro" else "pythia"
    end = "stage1-step0161186" if kind == "olmicro" else "step143000"
    j = json.loads((ma.HERE / "data" / a.series / f"{end}.json").read_text())
    arr = np.load(ma.HERE / "data" / a.series / f"{end}.npz")
    Rl = j["R_layer"]
    l0 = next((l for l, r in enumerate(Rl) if r > 100), int(np.argmax(Rl)))
    arch = ma.Arch(kind, ma.build(kind, ma.OLM if kind == "olmicro" else ma.PYS[1]))
    ma.load_weights(arch.m, kind, a.ckpt)
    ids = ma.load_batch(kind)
    chunk = 4 if kind == "olmicro" else 8
    # mean |h| per dim and per-dim mean at every layer >= l0 (one pass)
    nl = len(arch.blocks)
    acc_abs = {l: 0 for l in range(nl)}
    acc_mean = {l: 0 for l in range(nl)}

    def stat_hook(l):
        def h(mod, inp, out):
            o = (out[0] if isinstance(out, tuple) else out).float()
            acc_abs[l] = acc_abs[l] + o.abs().sum((0, 1)).cpu().double()
            acc_mean[l] = acc_mean[l] + o.sum((0, 1)).cpu().double()
        return h
    hs = [b.register_forward_hook(stat_hook(l)) for l, b in enumerate(arch.blocks)]
    with torch.no_grad():
        for s in range(0, ids.shape[0], chunk):
            arch.m(input_ids=ids[s:s + chunk].to(ma.DEV), use_cache=False, logits_to_keep=1)
    for h in hs:
        h.remove()
    ntok = ids.numel()
    K = torch.topk(acc_abs[l0] / ntok, a.k).indices.tolist()
    means = {l: (acc_mean[l] / ntok).float().to(ma.DEV) for l in range(nl)}
    Kt = torch.tensor(K, device=ma.DEV)
    out_tok = (arr["tok_max"] / np.array(j["median_abs"])[:, None, None] > 100).any(0)
    nrow, nrow_p = j["n_rows_gate"], j["n_rows_placebo"]

    def zero_edit(dims):
        def e(o, l):
            o = o.clone(); o[..., dims] = 0
            return o
        return e

    def rms_edit(o, l):
        o = o.clone(); v = o[..., Kt]
        o[..., Kt] = torch.sign(v) * v.pow(2).mean(-1, keepdim=True).sqrt()
        return o

    def mean_edit(o, l):
        o = o.clone(); o[..., Kt] = means[l][Kt].to(o.dtype)
        return o

    t0 = time.time()
    res = {"series": a.series, "end_rev": end, "l0": l0, "R_layer_end": Rl, "K": K, "k": a.k,
           "n_outlier_tokens": int(out_tok.sum())}
    base = f_only(arch, ids, chunk=chunk)
    res["base"] = summarize(*base, nrow, nrow_p, l0, out_tok)
    for nm, e in (("zero", zero_edit(Kt)), ("rms_matched", rms_edit), ("mean", mean_edit)):
        res[nm] = summarize(*f_only(arch, ids, e, l0, chunk), nrow, nrow_p, l0, out_tok)
        print(nm, res[nm], flush=True)
    rng = np.random.default_rng(0)
    others = [i for i in range(arch.mlp_in[0].weight.shape[1]) if i not in K]
    rand = []
    for r in range(a.nrand):
        dims = torch.tensor(rng.choice(others, a.k, replace=False), device=ma.DEV)
        rand.append(summarize(*f_only(arch, ids, zero_edit(dims), l0, chunk), nrow, nrow_p, l0, out_tok))
        if r % 10 == 9:
            print("random", r + 1, round(time.time() - t0), flush=True)
    res["random"] = rand
    for key in ("F_after", "F_all", "P_after"):
        dz = res["zero"][key] - res["base"][key]
        dr = np.array([x[key] - res["base"][key] for x in rand])
        res[f"delta_{key}"] = {"zero": dz, "random_q95": float(np.quantile(dr, 0.95)),
                               "random_q05": float(np.quantile(dr, 0.05)), "random_mean": float(dr.mean()),
                               "rank_zero_among_random_desc": int(1 + (dr > dz).sum()), "n_random": len(dr)}
    res["sec"] = round(time.time() - t0, 1)
    (ma.HERE / "results").mkdir(exist_ok=True)
    (ma.HERE / "results" / f"zeroing_{a.series}.json").write_text(json.dumps(res, indent=1))
    print("delta F_after zero", res["delta_F_after"], flush=True)


if __name__ == "__main__":
    main()
