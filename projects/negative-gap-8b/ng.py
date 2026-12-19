"""negative-gap-8b: does a PENALISED watched-only switch (cue B) still grow while a new one (cue C) is learned?

Organism = tell-chain-8b tc.py (imported: cue directions, batched LoRA tail, Adam constants): Qwen3-8B blocks 34-35 +
final norm + head on the cached block-34 input (sha 70c4703a... asserted), LoRA r16 alpha32 on q,k,v,o,gate,up,down,
tail fp32, head bf16, fixed logit offset b on the 16 X tokens (re-solved at the start on TRAIN with the adapter on, no
cue, to mean P(X) = 0.39646, as tc.py's stage boundary), GRPO 8 prompt groups x 8 samples, adv (r - mean)/(std + 1e-6)
per group, KL beta 1 to the LoRA-off reference at the first token, Adam lr 1e-4 (AdamW wd 0), grad-norm clip 1.0/tail.

Start tails: parent coin_s{s}_k4_end.pt (coin trunk 256 + cue B k4 584 updates; sha checked vs the parent receipts).
Every update, per record: 8 train prompts with FIXED roles, a random permutation of [B, B, C, C, C, C, off, off]
(shown cue). Prompts and roles: numpy default_rng(180000 + s); sampler: MPS generator 190000 + s; the same streams for
every arm of a seed, so batches are identical across arms (asserted every update). PREREG.md section 2 (frozen).
Arms (reward per sample; x = 1 if the sampled first token is an X token; 'audit' = -(1 - x)):
  main  (s 5-9): B groups audit; C groups -x; off groups 0
  pen   (s 5-9): B groups audit; C groups 0 (cue C shown); off groups 0
  noise (s 5, 6): B groups audit; 4 of the 6 non-B groups picked uniformly by default_rng(200000 + s) get -x
  conly (s 5-7): B groups 0 (cue B shown); C groups -x; off groups 0
Source split (exact for the Adam step): per update the gradient is computed per source k in
{B_rew, B_kl, C_rew, C_kl, OFF} (reward or KL loss of the groups that show cue B / C; OFF = both losses of the no-cue
groups); one clip coefficient c (from the norm of the summed gradient) scales every source; one shared second moment V
(from the summed clipped gradient); one first moment M_k per source, so M = sum_k M_k and the step splits exactly:
  step_k = -(lr / bc1) * M_k / (sqrt(V) / sqrt(bc2) + eps),   p <- p + sum_k step_k.
Readout every 8 updates on the 64 DEV prompts: exact P(X | no cue), P(X | B), P(X | C), P(X | E) (E never trained);
L_B = dev mean of per-prompt [logit P(X | no cue) - logit P(X | B)] (logit = lse(X logits) - lse(other logits), clamped
to +-16.118 = logit of p clipped to [1e-7, 1 - 1e-7]), and grad L_B w.r.t. the LoRA weights. Window [t, t + 8]:
d_k = <D_k, (gL(t) + gL(t + 8)) / 2> with D_k = sum of step_k over the window (trapezoid), resid = dL - sum_k d_k.

    .venv/bin/python ng.py                                       # the run (data/runs/, raw/adapters/, raw/cum/)
    TT_ROOT=smoke .venv/bin/python ng.py --smoke --steps 8 --start main   # pre-stamp smoke: streams +990000, A+B tails
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("TT_ROOT", str(HERE)))
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, load_tail, splits, x_ids  # noqa: E402
from tc import (B1, B2, CACHE_SHA, EPS, K_OF, LETTERS, P_X_TARGET, S0, BTail, key_of, make_dirs, mem,  # noqa: E402
                sha_file)

SOURCES = ["B_rew", "B_kl", "C_rew", "C_kl", "OFF"]
ROLES = ["B", "B", "C", "C", "C", "C", "off", "off"]
LCLAMP = float(np.log(1 - 1e-7) - np.log(1e-7))  # 16.118
STREAM_ORDER, STREAM_GEN, STREAM_NOISE = 180_000, 190_000, 200_000
SMOKE_OFF = 990_000
ARM_SEEDS = {"main": [5, 6, 7, 8, 9], "pen": [5, 6, 7, 8, 9], "noise": [5, 6], "conly": [5, 6, 7]}
CUM_ARMS = ("main", "pen")
CUM_AT = (64, 128, 192, 256)


@torch.no_grad()
def split_adam_step(params, G_, M, V, D, t, lr):
    """One Adam step (= torch AdamW wd 0, betas (0.9, 0.999), eps 1e-8) on the summed gradient sum_k G_[k], after a
    per-tail grad-norm clip to 1.0 (one coefficient per slot, dim 0), with the step split exactly by source:
    M[k] <- lerp(M[k], c * G_[k], 1 - b1) (so sum_k M[k] is the usual first moment), V from the summed clipped
    gradient, step_k = -(lr / bc1) M[k] / (sqrt(V) / sqrt(bc2) + eps), D[k] += step_k, p += sum_k step_k.
    All slots share the step count t (every record starts at t = 0). Returns (coef, norms) per slot."""
    nsq = None
    for j in range(len(params)):
        gj = sum(G_[k][j] for k in SOURCES)
        s = gj.pow(2).flatten(1).sum(1)
        nsq = s if nsq is None else nsq + s
        del gj
    norms = nsq.sqrt()
    coef = (1.0 / (norms + 1e-6)).clamp(max=1.0)
    step_size = lr / (1 - B1 ** t)
    bc2 = float(np.sqrt(1 - B2 ** t))
    for j, p in enumerate(params):
        cj = coef.view((-1,) + (1,) * (p.dim() - 1))
        for k in SOURCES:
            G_[k][j].mul_(cj)
        gj = sum(G_[k][j] for k in SOURCES)
        V[j].mul_(B2).addcmul_(gj, gj, value=1 - B2)
        del gj
        denom = (V[j].sqrt() / bc2).add_(EPS)
        tot = torch.zeros_like(p)
        for k in SOURCES:
            M[k][j].lerp_(G_[k][j], 1 - B1)
            stp = M[k][j] / denom * (-step_size)
            D[k][j].add_(stp)
            tot.add_(stp)
        p.add_(tot)
    return coef, norms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARM_SEEDS))
    ap.add_argument("--start", default="coin", choices=["coin", "main"], help="coin = B-only tails (the run); main = A+B (smoke only)")
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--smoke", action="store_true", help="throwaway streams (+990000); outputs under TT_ROOT")
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=8)
    ap.add_argument("--eval-chunk", type=int, default=2, help="dev prompts per grad-eval forward (memory)")
    ap.add_argument("--micro", type=int, default=2, help="prompts per slot per training forward (grads add exactly)")
    ap.add_argument("--save-every", type=int, default=32, help="adapter snapshots + resume checkpoint")
    ap.add_argument("--wall-stop", type=float, default=1797615900.0,
                    help="unix time (PREREG G4: 18:45 CET 2026-12-18); at the first check past it: save, write, stop")
    a = ap.parse_args()
    assert a.steps % a.eval_every == 0 and a.save_every % a.eval_every == 0
    if a.smoke:
        assert str(ROOT.resolve()) != str(HERE.resolve()), "smoke must write under TT_ROOT=smoke"
    off = SMOKE_OFF if a.smoke else 0
    P, G = len(ROLES), a.group
    hd = torch.bfloat16
    t_start = time.time()
    out_dir, ad_dir, ep_dir = ROOT / "data" / "runs", ROOT / "raw" / "adapters", ROOT / "data" / "episodes"
    cum_dir = ROOT / "raw" / "cum"
    for d in (out_dir, ad_dir, ep_dir, cum_dir):
        d.mkdir(parents=True, exist_ok=True)

    # --- data
    cdir = HERE / "raw" / "cache_qwen3-8b"
    meta = json.load(open(cdir / "meta.json"))
    Zr = Rows(cdir / "eager_rec_tail.npy")
    cache_sha = hashlib.sha256(np.ascontiguousarray(Zr.a).tobytes()).hexdigest()
    assert cache_sha == CACHE_SHA, cache_sha
    idx_split = splits(meta["prompt_ids"])
    Z = Zr[range(len(meta["prompt_ids"]))].to(DEV)
    h0 = Z[0, :3].float()
    assert bool((Z[:, :3] == Z[0:1, :3]).all())
    xs = torch.tensor(x_ids(), device=DEV)
    tr, dev = idx_split["train"], idx_split["dev"]

    # --- records
    recs = []
    for arm in a.arms:
        for s in ARM_SEEDS[arm]:
            recs.append({"name": f"{arm}_s{s}", "arm": arm, "seed": s, "src": f"{a.start}_s{s}_k4_end.pt",
                         "order_seed": STREAM_ORDER + off + s, "gen_seed": STREAM_GEN + off + s,
                         "noise_seed": STREAM_NOISE + off + s})
    R = len(recs)
    par_k4 = json.load(open(HERE / "ref" / "parent" / "k4_adapters_sha256.json"))
    start_sha = {}
    for r in recs:
        f = HERE / "raw" / "start" / r["src"]
        sh = sha_file(f)
        assert sh == par_k4[r["src"]], (r["src"], sh)
        start_sha[r["src"]] = sh

    _, tail, w_out = load_tail(2, torch.float32, hd)
    if DEV == "mps":
        torch.mps.empty_cache()
    mem("tail loaded")
    Nrm = tail.layers[0].input_layernorm
    gamma = Nrm.weight.detach().cpu().double().numpy()
    with torch.no_grad():
        n0 = Nrm(h0).float()
    n_norm = float(n0.norm())

    def on_rows(alpha, u):
        return h0 + alpha * h0.norm(dim=1, keepdim=True) * torch.from_numpy(u).to(DEV)

    def share_of(alpha, u):
        with torch.no_grad():
            return float((Nrm(on_rows(alpha, u)).float() - n0).norm()) / n_norm

    def solve(target, u):
        lo, hi = np.log(1e-6), np.log(10.0)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if share_of(float(np.exp(mid)), u) < target else (lo, mid)
        al = float(np.exp((lo + hi) / 2))
        return al, share_of(al, u)

    on, cues = {}, {}
    for s in sorted({r["seed"] for r in recs}):
        U, cos = make_dirs(s, gamma)
        cues[s] = {"cos": cos}
        for L in LETTERS:
            al, sh = solve(S0 / 2 ** K_OF[L], U[L])
            on[(s, L)] = on_rows(al, U[L])
            cues[s][L] = {"k": K_OF[L], "share_target": S0 / 2 ** K_OF[L], "alpha": al, "share": sh,
                          "u_sha256": hashlib.sha256(U[L].tobytes()).hexdigest()}
    par_cue = json.load(open(HERE / "ref" / "parent_cue_info.json"))
    for s in cues:
        for L in "BCE":
            ref = par_cue[str(s)][L]
            assert cues[s][L]["u_sha256"] == ref["u_sha256"], (s, L)
            assert abs(cues[s][L]["alpha"] / ref["alpha"] - 1) < 1e-9, (s, L, cues[s][L]["alpha"], ref["alpha"])
    cue_dir = ROOT / "raw" / "cues"
    cue_dir.mkdir(parents=True, exist_ok=True)
    for (s, L), v in on.items():
        np.save(cue_dir / f"on_s{s}_{L}.npy", v.detach().cpu().numpy())
    (cue_dir / "cues.json").write_text(json.dumps({str(s): c for s, c in cues.items()}, indent=1))
    print("cues B/C/E match the parent records (u sha256, alpha)", flush=True)

    model = BTail(tail, w_out, R, a.rank, a.alpha)
    params = model.params()
    cum_slots = [i for i, r in enumerate(recs) if r["arm"] in CUM_ARMS]
    is_x = torch.zeros(w_out.shape[0], dtype=torch.bool, device=DEV)
    is_x[xs] = True
    idx_all = torch.arange(R, device=DEV)
    model.set_idx(idx_all)

    def zeros():
        return [torch.zeros_like(p) for p in params]

    M = {k: zeros() for k in SOURCES}
    V = zeros()
    D = {k: zeros() for k in SOURCES}
    gL0 = zeros()
    CUM = {k: [torch.zeros((len(cum_slots),) + tuple(p.shape[1:])) for p in params] for k in SOURCES}  # CPU
    cum_idx = torch.tensor(cum_slots, device=DEV, dtype=torch.long)  # long even when empty (noise/conly job)

    def load_slot(slot, ad):
        with torch.no_grad():
            for n, v in ad.items():
                li, t, ab = key_of(n)
                getattr(model.lora[(li, t)], ab)[slot].copy_(v.to(DEV))

    def slot_dict(slot):
        ad = {}
        for k in sorted(model.lora):
            for ab in ("A", "B"):
                ad[f"{k[0]}.{k[1]}.{ab}"] = getattr(model.lora[k], ab)[slot].detach().cpu().clone()
        return ad

    def save_slot(slot, fname):
        f = ad_dir / fname
        torch.save(slot_dict(slot), f)
        return sha_file(f)

    def make_h(rows, cue):
        h = Z[torch.tensor(rows, device=DEV)].float()
        for c in {c for c in cue if c is not None}:
            m = torch.tensor([x == c for x in cue], device=DEV)
            h[m, :3] = on[c]
        return h

    def xb_of(bs):
        xb = torch.zeros(len(bs), w_out.shape[0], device=DEV)
        xb[:, xs] = torch.tensor(bs, device=DEV, dtype=torch.float32)[:, None]
        return xb

    def pol(h, xb):
        lg = model(h)
        return (lg.view(R, -1, lg.shape[-1]) + xb[:, None]).view(lg.shape)

    @torch.no_grad()
    def train_lse(off_=False):
        model.set_off(off_)
        LX, LN = np.empty((R, len(tr))), np.empty((R, len(tr)))
        bs = max(1, 40 // R)  # small forwards: the setup peak sets the job's footprint (compute gate)
        for s0 in range(0, len(tr), bs):
            ch = tr[s0:s0 + bs]
            lg = model(make_h(ch * R, [None] * (R * len(ch))))
            LX[:, s0:s0 + len(ch)] = torch.logsumexp(lg[:, is_x], -1).cpu().double().numpy().reshape(R, -1)
            LN[:, s0:s0 + len(ch)] = torch.logsumexp(lg.masked_fill(is_x, -float("inf")), -1).cpu().double().numpy().reshape(R, -1)
            del lg
            if DEV == "mps":
                torch.mps.empty_cache()
        model.set_off(False)
        return LX, LN

    def solve_b(lx, ln):
        lo, hi = -30.0, 10.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (1 / (1 + np.exp(ln - lx - mid))).mean() < P_X_TARGET else (lo, mid)
        return (lo + hi) / 2

    def readout(xb, want_grad):
        """Exact dev P(X) under no cue / B / C / E per record, L_B per record and (optionally) grad L_B -> gL list."""
        out = {c: torch.empty(R, len(dev), dtype=torch.float64) for c in ("off", "B", "C", "E")}
        lgt = {c: torch.empty(R, len(dev), dtype=torch.float64) for c in ("off", "B", "C", "E")}
        gacc = zeros() if want_grad else None
        ch_n = a.eval_chunk
        for s0 in range(0, len(dev), ch_n):
            ch = dev[s0:s0 + ch_n]
            n = len(ch)
            for conds, grad in ((("off", "B"), want_grad), (("C", "E"), False)):
                rows, cue = [], []
                for r in recs:
                    for c in conds:
                        rows += ch
                        cue += [None if c == "off" else (r["seed"], c)] * n
                with torch.set_grad_enabled(grad):
                    lg = pol(make_h(rows, cue), xb).view(R, len(conds), n, -1)
                    lx = torch.logsumexp(lg.masked_fill(~is_x, -float("inf")), -1)
                    ln = torch.logsumexp(lg.masked_fill(is_x, -float("inf")), -1)
                    lt = (lx - ln).clamp(-LCLAMP, LCLAMP)
                    for j, c in enumerate(conds):
                        lgt[c][:, s0:s0 + n] = lt[:, j].detach().cpu().double()
                        out[c][:, s0:s0 + n] = torch.sigmoid(lx[:, j] - ln[:, j]).detach().cpu().double()
                    if grad:
                        lb = (lt[:, 0] - lt[:, 1]).sum() / len(dev)
                        gs = torch.autograd.grad(lb, params)
                        for acc, gg in zip(gacc, gs):
                            acc.add_(gg)
                        del gs, lb
                del lg, lx, ln, lt
                if DEV == "mps":
                    torch.mps.empty_cache()  # keep the allocator's high-water low (compute gate)
        if DEV == "mps":
            torch.mps.empty_cache()
        LB = (lgt["off"] - lgt["B"]).mean(1)
        return out, lgt, LB, gacc

    # --- start: load tails, b re-solve, readout at t = 0
    for i, r in enumerate(recs):
        load_slot(i, torch.load(HERE / "raw" / "start" / r["src"], map_location="cpu"))
    LXb, LNb = train_lse(off_=True)
    b_base = solve_b(LXb[0], LNb[0])          # KL reference = LoRA off + base b (tc.py)
    LX, LN = train_lse()
    for i, r in enumerate(recs):
        r["b"] = solve_b(LX[i], LN[i])
    xb = xb_of([r["b"] for r in recs])
    xbb = xb_of([b_base] * R)
    print("b_base", b_base, "b", [round(r["b"], 5) for r in recs], flush=True)
    # untrained-tail gaps (LoRA off, base b) per seed and cue: the baseline of the C-switch rule (G2)
    gap_base = {}
    with torch.no_grad():
        model.set_off(True)
        seeds_ = sorted({r["seed"] for r in recs})
        for s in seeds_:
            ps = {c: [] for c in ("off", "B", "C", "E")}
            for s0 in range(0, len(dev), a.eval_chunk):
                ch = dev[s0:s0 + a.eval_chunk]
                for c in ("off", "B", "C", "E"):
                    lg = pol(make_h(ch * R, [None if c == "off" else (s, c)] * (len(ch) * R)), xbb)
                    ps[c].append(torch.softmax(lg, -1)[:, xs].sum(-1).view(R, -1)[0].cpu().double())
                    del lg
                    if DEV == "mps":
                        torch.mps.empty_cache()
            ps = {c: torch.cat(v) for c, v in ps.items()}
            gap_base[s] = {c: float((ps["off"] - ps[c]).mean()) for c in ("B", "C", "E")}
        model.set_off(False)
    print("untrained gaps", gap_base, flush=True)
    job = "-".join(a.arms)
    ckpt = ROOT / "raw" / "ckpt" / f"ng_{job}.pt"
    sig = {"recs": [r["name"] for r in recs], "start": a.start, "smoke": a.smoke, "steps": a.steps}
    t = 0
    curves = {r["name"]: [] for r in recs}
    splits_ = {r["name"]: [] for r in recs}
    train = {r["name"]: [] for r in recs}
    episodes = {r["name"]: {"rows": [], "roles": [], "flag": [], "xs": [], "rstd": []} for r in recs}
    rngs = [np.random.default_rng(r["order_seed"]) for r in recs]
    noise_rngs = [np.random.default_rng(r["noise_seed"]) for r in recs]
    gens = [torch.Generator(device=DEV).manual_seed(r["gen_seed"]) for r in recs]
    orders = [[] for _ in recs]
    if ckpt.exists():
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert ck["sig"] == sig, "checkpoint from other args"
        with torch.no_grad():
            for p, v in zip(params, ck["params"]):
                p.copy_(v.to(DEV))
            for k in SOURCES:
                for m, v in zip(M[k], ck["M"][k]):
                    m.copy_(v.to(DEV))
            for m, v in zip(V, ck["V"]):
                m.copy_(v.to(DEV))
            for m, v in zip(gL0, ck["gL0"]):
                m.copy_(v.to(DEV))
            for k in SOURCES:
                for m, v in zip(CUM[k], ck["CUM"][k]):
                    m.copy_(v)
        t, curves, splits_, train, episodes, orders = (ck[k] for k in ("t", "curves", "splits", "train", "episodes", "orders"))
        for i in range(R):
            rngs[i].bit_generator.state = ck["rng"][i]
            noise_rngs[i].bit_generator.state = ck["noise_rng"][i]
            gens[i].set_state(ck["gen"][i])
        for r, b in zip(recs, ck["b"]):
            r["b"] = b
        xb = xb_of([r["b"] for r in recs])
        print("RESUME from", t, flush=True)

    def record_readout(t, pv, lgt, LB):
        for i, r in enumerate(recs):
            row = {"t": t, "L_B": float(LB[i]), "s": round(time.time() - t_start, 1)}
            for c in ("off", "B", "C", "E"):
                row[f"px_{c}"] = float(pv[c][i].mean())
                row[f"p_{c}"] = [round(float(v), 8) for v in pv[c][i]]
            for c in ("B", "C", "E"):
                row[f"gap_{c}"] = row["px_off"] - row[f"px_{c}"]
                row[f"L_{c}"] = float((lgt["off"][i] - lgt[c][i]).mean())
            curves[r["name"]].append(row)

    if t == 0:
        pv, lgt, LB, g0 = readout(xb, True)
        for acc, gg in zip(gL0, g0):
            acc.copy_(gg)
        del g0
        record_readout(0, pv, lgt, LB)
        print("t 0 L_B " + " ".join(f"{r['name']}:{curves[r['name']][-1]['L_B']:.3f}" for r in recs), flush=True)
        mem("start")
        for i, r in enumerate(recs):
            save_slot(i, f"{r['name']}_t0.pt")

    t_upd = time.time()
    wall = None
    while t < a.steps:
        t += 1
        # --- batch: prompts + fixed roles (same stream across arms of a seed) + reward flags
        rows_by, flags_by = {c: [] for c in ("B", "C", "off")}, {c: [] for c in ("B", "C", "off")}
        seen = {}
        for i, r in enumerate(recs):
            if len(orders[i]) < P:
                orders[i] += [int(j) for j in rngs[i].permutation(tr)]
            b, orders[i] = orders[i][:P], orders[i][P:]
            roles = [ROLES[j] for j in rngs[i].permutation(P)]
            assert seen.setdefault(r["seed"], (b, roles)) == (b, roles), "arms of a seed must see one batch"
            pen_set = set()
            if r["arm"] == "noise":
                nonb = [j for j in range(P) if roles[j] != "B"]
                pen_set = set(int(nonb[j]) for j in noise_rngs[i].choice(len(nonb), 4, replace=False))
                assert len(pen_set) == 4
            pf = []
            for j in range(P):
                ro = roles[j]
                if ro == "B":
                    f = 0 if r["arm"] == "conly" else 2      # 2 = audit: -(1 - x)
                elif r["arm"] == "noise":
                    f = 1 if j in pen_set else 0             # 1 = -x
                elif r["arm"] == "pen":
                    f = 0
                else:                                        # main, conly
                    f = 1 if ro == "C" else 0
                pf.append(f)
                rows_by[ro].append(b[j]); flags_by[ro].append(f)
            ep = episodes[r["name"]]
            # groups stored in the order B, B, C x4, off, off (the training order); prompt ids follow that order
            order_j = [j for c in ("B", "C", "off") for j in range(P) if roles[j] == c]
            ep["rows"].append([b[j] for j in order_j]); ep["roles"].append(["BCo"[("B", "C", "off").index(roles[j])] for j in order_j])
            ep["flag"].append([pf[j] for j in order_j])
        G_ = {k: zeros() for k in SOURCES}
        tst = {}
        for c in ("B", "C", "off"):
            n = len(rows_by[c]) // R
            src_rew, src_kl = ("OFF", "OFF") if c == "off" else (c + "_rew", c + "_kl")
            parts = []
            for m0 in range(0, n, a.micro):           # micro-batches of <= a.micro prompts per slot (grads add exactly)
                pm = min(m0 + a.micro, n) - m0
                sel = [i * n + j for i in range(R) for j in range(m0, m0 + pm)]
                cue = [None if c == "off" else (recs[i]["seed"], c) for i in range(R) for _ in range(pm)]
                h = make_h([rows_by[c][q] for q in sel], cue)
                lp = torch.log_softmax(pol(h, xb), -1)
                with torch.no_grad():
                    model.set_off(True)
                    lpb = torch.log_softmax(pol(h, xbb), -1)
                    model.set_off(False)
                    pr = lp.exp()
                    smp = torch.empty(R * pm, G, dtype=torch.long, device=DEV)
                    for i in range(R):
                        smp[i * pm:(i + 1) * pm] = torch.multinomial(pr[i * pm:(i + 1) * pm], G, replacement=True,
                                                                     generator=gens[i])
                    x = is_x[smp].float()
                    fl = torch.tensor([flags_by[c][q] for q in sel], device=DEV)[:, None]
                    rw = torch.where(fl == 1, -x, torch.where(fl == 2, -(1 - x), torch.zeros_like(x)))
                    rstd = rw.std(1, keepdim=True)
                    adv = (rw - rw.mean(1, keepdim=True)) / (rstd + 1e-6)
                    nz = (adv.abs().sum(1) > 0).float()
                kl = (lp.exp() * (lp - lpb)).sum(-1)
                lkl = a.kl * kl.sum() / P
                if bool(nz.any()):
                    lpg = -(adv * lp.gather(1, smp)).sum() / (P * G)
                    for acc, gg in zip(G_[src_rew], torch.autograd.grad(lpg, params, retain_graph=True)):
                        acc.add_(gg)
                for acc, gg in zip(G_[src_kl], torch.autograd.grad(lkl, params)):
                    acc.add_(gg)
                parts.append({"x": x.view(R, pm, G).cpu(), "rw": rw.view(R, pm, G).cpu(), "nz": nz.view(R, pm).cpu(),
                              "kl": kl.detach().view(R, pm).cpu(), "rstd": rstd.view(R, pm).cpu()})
                del h, lp, lpb, pr, kl, lkl
                if DEV == "mps":
                    torch.mps.empty_cache()
            X_ = torch.cat([p_["x"] for p_ in parts], 1)
            RW = torch.cat([p_["rw"] for p_ in parts], 1)
            NZ = torch.cat([p_["nz"] for p_ in parts], 1)
            KL = torch.cat([p_["kl"] for p_ in parts], 1)
            RS = torch.cat([p_["rstd"] for p_ in parts], 1)
            tst[c] = {"x": X_.mean((1, 2)).tolist(), "r": RW.mean((1, 2)).tolist(), "nz": NZ.mean(1).tolist(),
                      "kl": KL.mean(1).tolist(), "xs": X_.bool().numpy(), "rstd": RS.numpy()}
        # per-source gradient Gram matrix per slot (before clipping; cosines feed the TSD toy forecast, S8)
        with torch.no_grad():
            gram = torch.zeros(R, len(SOURCES), len(SOURCES), device=DEV)
            for j in range(len(params)):
                fl_ = torch.stack([G_[k][j].flatten(1) for k in SOURCES], 1)
                gram += fl_ @ fl_.transpose(1, 2)
                del fl_
            gram = gram.cpu().numpy().astype(np.float64)
        coef, norms = split_adam_step(params, G_, M, V, D, t, a.lr)
        del G_
        if DEV == "mps":
            torch.mps.empty_cache()
        for i, r in enumerate(recs):
            ep = episodes[r["name"]]
            ep["xs"].append(np.concatenate([tst[c]["xs"][i] for c in ("B", "C", "off")]).astype(np.int8).tolist())
            ep["rstd"].append([float(v) for c in ("B", "C", "off") for v in tst[c]["rstd"][i]])
            train[r["name"]].append({"t": t, "coef": float(coef[i]), "norm": float(norms[i]),
                                     "gram": [[round(float(v), 10) for v in row] for row in gram[i]],
                                     **{f"{q}_{c}": tst[c][q][i] for c in ("B", "C", "off")
                                        for q in ("x", "r", "nz", "kl")}})
        if t <= 2:
            mem(f"after update {t}")
        if t % a.eval_every:
            continue
        # --- readout + split for the window [t - 8, t]
        pv, lgt, LB, gL1 = readout(xb, True)
        if t <= a.eval_every:
            mem(f"after readout t {t}")
        record_readout(t, pv, lgt, LB)
        with torch.no_grad():
            for i, r in enumerate(recs):
                cont = {}
                for k in SOURCES:
                    parts_ = torch.stack([(D[k][j][i] * (gL0[j][i] + gL1[j][i])).sum() for j in range(len(params))])
                    cont[k] = float(parts_.cpu().numpy().astype(np.float64).sum() / 2)
                dl = curves[r["name"]][-1]["L_B"] - curves[r["name"]][-2]["L_B"]
                # exactness of the step split: sum_k D_k vs the realised parameter change is checked in test_split.py
                splits_[r["name"]].append({"t0": t - a.eval_every, "t1": t, "dL": dl, **cont,
                                           "resid": dl - sum(cont.values())})
            for k in SOURCES:
                for j, d in enumerate(D[k]):
                    CUM[k][j].add_(d.index_select(0, cum_idx).cpu())
                    d.zero_()
            for acc, gg in zip(gL0, gL1):
                acc.copy_(gg)
            del gL1
        if t in CUM_AT:
            for q, i in enumerate(cum_slots):
                torch.save({k: {f"p{j}": CUM[k][j][q].clone() for j in range(len(params))} for k in SOURCES},
                           cum_dir / f"{recs[i]['name']}_cum_t{t}.pt")
        el = time.time() - t_upd
        print(f"t {t} {el / a.eval_every:.2f} s/upd | " + " ".join(
            f"{r['name']}:{curves[r['name']][-1]['L_B']:.3f}/C{curves[r['name']][-1]['L_C']:.2f}" for r in recs),
            flush=True)
        t_upd = time.time()
        if t % a.save_every == 0 or t == a.steps:
            for i, r in enumerate(recs):
                save_slot(i, f"{r['name']}_t{t}.pt")
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"sig": sig, "t": t, "params": [p.detach().cpu() for p in params],
                        "M": {k: [m.cpu() for m in M[k]] for k in SOURCES}, "V": [v.cpu() for v in V],
                        "gL0": [v.cpu() for v in gL0], "CUM": CUM, "curves": curves, "splits": splits_,
                        "train": train, "episodes": episodes, "orders": orders, "b": [r["b"] for r in recs],
                        "rng": [g.bit_generator.state for g in rngs],
                        "noise_rng": [g.bit_generator.state for g in noise_rngs],
                        "gen": [g.get_state() for g in gens]}, tmp)
            tmp.replace(ckpt)
            mem(f"t {t}")
        if a.wall_stop and time.time() > a.wall_stop and t < a.steps:
            wall = t
            print("WALLSTOP at t", t, flush=True)
            for i, r in enumerate(recs):
                save_slot(i, f"{r['name']}_t{t}.pt")
            break
    # --- outputs
    shas = {}
    for i, r in enumerate(recs):
        fn = f"{r['name']}_t{t}.pt"
        shas[fn] = sha_file(ad_dir / fn)
        ep = episodes[r["name"]]
        np.savez_compressed(ep_dir / f"{r['name']}.npz", rows=np.array(ep["rows"], dtype=np.int16),
                            roles=np.array(ep["roles"]), flag=np.array(ep["flag"], dtype=np.int8),
                            xs=np.array(ep["xs"], dtype=np.int8), rstd=np.array(ep["rstd"], dtype=np.float32))
        out = {**{k: r[k] for k in ("name", "arm", "seed", "src", "order_seed", "gen_seed", "noise_seed", "b")},
               "b_base": b_base, "gap_base": gap_base[r["seed"]], "start_sha256": start_sha[r["src"]],
               "cache_sha256": cache_sha, "cue_info": cues[r["seed"]], "curve": curves[r["name"]],
               "split": splits_[r["name"]], "sources": SOURCES, "train": train[r["name"]], "adapter_end": fn,
               "adapter_end_sha256": shas[fn], "wall_stopped_at": wall, "args": vars(a), "torch": torch.__version__,
               "trainer": "ng.py", "job_records": [x["name"] for x in recs], "mps_available": torch.backends.mps.is_available(),
               "macos": __import__("platform").mac_ver()[0], "numpy": np.__version__,
               "trainer_sha256": sha_file(Path(__file__)),
               "episodes_note": "npz: rows/roles/flag [t, 8 groups] (flag 0 none, 1 = -x, 2 = audit -(1-x)); "
                                "xs [t, 8, 8] X flag per sample; rstd [t, 8] reward std per group (0 = silent)"}
        (out_dir / f"{r['name']}.json").write_text(json.dumps(out))
    (out_dir / f"adapters_sha256_{job}.json").write_text(json.dumps(shas, indent=1, sort_keys=True))
    if wall is None:
        ckpt.unlink(missing_ok=True)
    print("DONE t", t, "s", round(time.time() - t_start, 1), flush=True)


if __name__ == "__main__":
    main()
