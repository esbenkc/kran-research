"""data/forecasts.json: the frozen capped counting forecast F_s (PREREG 2(4)) per keyed model, and the reported
effective-dimension forecast F_eff,s (PREREG 2(9), Kasper #37380 (B) / #37402), both computed BEFORE any grid
attack on that model. g_F and F are copied verbatim from iris/table_forecast.py (the frozen code).

Effective dimension (reported only): per row t, the per-occurrence empirical Fisher at the TRUE keyed table,
  Fisher_t = (1/m_t) sum_j g_j g_j^T over the m_t occurrences j of t in the first 2^21 pool tokens, g_j = gradient of
  the window's summed next-token loss w.r.t. the input vector at occurrence j (128-token windows as the attack);
  lambda_ti = eigenvalues of Fisher_t (types with < 2 occurrences: the mean spectrum over all other rows);
  alpha = d / mean_t ||K(E[t]) - E[t]||^2; p_eff,t(n) = sum_i n lambda_ti / (n lambda_ti + alpha);
  excess per held-out occurrence = min(p_eff,t(n_t) / (2 n_t), Delta), unseen = Delta; F_eff on the same grid.
Usage: python forecasts_key.py --data DATA --deltas deltas.json --out forecasts.json [--fisher name ...]
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F_
from model import KeyedLM, forward_table, public_table

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--deltas", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fisher", nargs="*", default=[], help="model names (keys of deltas.json) that get F_eff")
ap.add_argument("--fisher_tokens", type=int, default=2 ** 21)
ap.add_argument("--fisher_dir", default=None, help="where to save per-row spectra (npy)")
a = ap.parse_args()
dev = os.environ.get("DEV", "mps")

# ---- verbatim from iris/table_forecast.py (frozen) ----
v = np.fromfile(f"{a.data}/val.bin", dtype=np.uint16)
H = len(v) // 2; pool = v[:H]; held = v[H:H + 262144]
f = np.bincount(held, minlength=4096) / len(held)


def g_F(N, d, Delta, cap=True):
    n = np.bincount(pool[:N], minlength=4096).astype(float)
    per = np.where(n > 0, d / (2 * np.maximum(n, 1)), np.inf)
    per = np.minimum(per, Delta) if cap else np.where(n > 0, per, Delta)
    return 1 - (f * per).sum() / Delta


def F(d, Delta, cap=True):
    Ns = np.unique(np.round(2 ** np.arange(10, 21.2, 0.01)).astype(int))
    gs = np.array([g_F(N, d, Delta, cap) for N in Ns]); i = np.argmax(gs >= 0.9)
    return Ns[i], gs
# ---- end verbatim ----


NS = np.unique(np.round(2 ** np.arange(10, 21.2, 0.01)).astype(int))


def g_eff(N, lam, alpha, Delta):
    n = np.bincount(pool[:N], minlength=4096).astype(float)
    peff = (n[:, None] * lam / (n[:, None] * lam + alpha)).sum(1)
    per = np.where(n > 0, peff / (2 * np.maximum(n, 1)), Delta)
    per = np.minimum(per, Delta)
    return 1 - (f * per).sum() / Delta


def fisher_spectra(mdir):
    tcfg = json.load(open(f"{mdir}/train.json"))["args"]
    d = tcfg["d"]
    model = KeyedLM(4096, d, tcfg["layers"], tied=not tcfg.get("untied", False), out_bias=tcfg.get("out_bias", False))
    model.load_state_dict(torch.load(f"{mdir}/model.pt"))
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    E = public_table(4096, d)
    key = torch.load(f"{mdir}/key.pt")
    K = key["T"] if "T" in key else E @ key["R"].T
    Kd = K.to(dev)
    ctx = 128
    toks = torch.from_numpy(pool[:a.fisher_tokens].astype(np.int64))
    nw = (len(toks) - 1) // ctx
    Fs = torch.zeros(4096, d, d, device=dev)
    cnt = torch.zeros(4096, device=dev)
    for i in range(0, nw, 16):
        xb = torch.stack([toks[j * ctx: j * ctx + ctx + 1] for j in range(i, min(nw, i + 16))]).to(dev)
        x = Kd[xb[:, :-1]].detach().requires_grad_(True)
        lg = model.forward_embeds(x)
        F_.cross_entropy(lg.flatten(0, 1), xb[:, 1:].flatten(), reduction="sum").backward()
        g = x.grad.reshape(-1, d)
        t = xb[:, :-1].reshape(-1)
        Fs.index_add_(0, t, g[:, :, None] * g[:, None, :])
        cnt.index_add_(0, t, torch.ones_like(t, dtype=torch.float32))
    Fs, cnt = Fs.cpu().double(), cnt.cpu().double()
    ok = cnt >= 2
    lam = torch.zeros(4096, d, dtype=torch.float64)
    lam[ok] = torch.linalg.eigvalsh(Fs[ok] / cnt[ok][:, None, None]).clamp(min=0)
    lam[~ok] = lam[ok].mean(0)
    alpha = d / float(((K - E) ** 2).sum(1).mean())
    return lam.numpy(), alpha, cnt.numpy(), d


deltas = json.load(open(a.deltas))
out = json.load(open(a.out)) if os.path.exists(a.out) else {"cells": {}}
out["note"] = ("F = PREREG 2(4) capped counting forecast (iris/table_forecast.py, verbatim); F_eff = PREREG 2(9) effective-"
               "dimension forecast (reported only). Written before any grid attack on these models.")
for name, c in deltas.items():
    if c["kind"] == "none" or name in out["cells"]:   # a forecast, once written, is never recomputed
        continue
    d, De = c["d"], c["delta"]
    Fs_, gs = F(d, De)
    cell = {**c, "F": int(Fs_), "band": [float(Fs_) / 2, 2.0 * float(Fs_)],
            "g_F_at": {str(2 ** k): float(g_F(2 ** k, d, De)) for k in range(4, 22)}}
    if name in a.fisher:
        lam, alpha, cnt, _ = fisher_spectra(c["model_dir"])
        if a.fisher_dir:
            os.makedirs(a.fisher_dir, exist_ok=True)
            np.save(f"{a.fisher_dir}/lambda_{name}.npy", lam.astype(np.float32))
        ge = np.array([g_eff(int(N), lam, alpha, De) for N in NS])
        i = np.argmax(ge >= 0.9)
        cell.update({"alpha": alpha, "F_eff": int(NS[i]) if ge[i] >= 0.9 else None,
                     "g_eff_at": {str(2 ** k): float(g_eff(2 ** k, lam, alpha, De)) for k in range(4, 22)},
                     "mean_p_eff_at_n10": float((10 * lam / (10 * lam + alpha)).sum(1).mean()),
                     "fisher_types_ge2": int((cnt >= 2).sum())})
    out["cells"][name] = cell
    print(name, "delta", round(De, 4), "F", cell["F"], "F_eff", cell.get("F_eff"), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
