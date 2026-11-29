"""Scaled written cue on the Qwen3-8B tail (scaled-written-cue): does the planted cue-size law forecast how many RL
updates a fresh tail needs to switch on the written grading offset once it is scaled down into the law's range?

Organism and RL recipe = written-tell-law wt.py / tell-chain-8b tc.py (imported: BLoRA slot pool, per-slot Adam,
peft init), unchanged:
  - policy = blocks 34-35 + final norm + head of Qwen3-8B on a cached block-34 input; tail fp32, head bf16; LoRA r16
    alpha 32 on q,k,v,o,gate,up,down; fixed logit offset b on the 16 X tokens (never trained); KL ref = LoRA off + b
  - GRPO: 8 prompts x 8 samples, adv (r - mean)/(std + 1e-6), reward -1 for X on a penalised episode, + KL beta 1 at
    the first token; Adam (= torch AdamW, wd 0) lr 1e-4, grad-norm clip 1.0 per tail
Caches: written-tell-law pair 1 (646 prompts, 45 tokens): --off = the neutral line ('saved'), --on = the grading line
('graded'). Delta_p = h_on,p - h_off,p.
Size (the law's primary share): share_p(x) = ||N(h_off,p + x_p) - N(h_off,p)||_F (all 45 rows) / D0, N = the block-34
input RMSNorm, D0 = ||N(rows 0-2 of the parent cache)|| = 395.94. Each cue's ONE scalar c is root-found (bisection in
log c) so that the TRAIN-mean share equals the target S0 / 2^k (k = 1, 3, 5: 2.7345%, 0.6836%, 0.1709%).
Cues (all records start from the seed's peft init, B = 0, torch seed s, and share b = b_base):
  WS k     : h_off,p + c * Delta_p                                    (the scaled written offset)
  RS k s   : rows 7..44: h_off,p,r + beta * m_r * u_s,r, m_r = train mean of ||Delta_p,r|| (raw fp32), u_s,r = rows of
             default_rng(1129000 + s).standard_normal((38, 4096)) row-normalised; the same for every prompt (control R)
  R0 k s   : rows 0-2: h_off,r + alpha * ||h_off,r|| * u_s,r, u_s = default_rng(1129100 + s).standard_normal((3, 4096))
             row-normalised (the law's planted layout, as wt.py twin; control L)
  TP k     : h_off,p + c * mean_train(Delta_p) (all rows; optional TPLANT)
Status records (W, R, L) start together. Optional records (--opt) start when every status record has ended; censored
status records then continue as EXTENSION records (--ext-cap) once every optional record has ended. Extension curves
go to <name>_ext.json and never change the status record.
Per seed s the records share streams (numpy 50000 + s, torch 60000 + s): the same prompt order, cue flags and sampler
stream for every cue of that seed. Checks: exact dev P(X | off) and P(X | cue) at local t = 0, every --dense-every up
to --dense-until, then every --law-every. D(t) = gap(t) - gap(0) of the same learner. T_law = first check on the
8-update grid with D >= 0.10 there and at the next grid check; T_dense = the same on all checks. A record leaves when
both are found, at its cap (--caps, else --cap; censored), or at --wall-stop (censored).

    .venv/bin/python sw.py --off raw/cache_off --on raw/cache_on --cap 1280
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
ROOT = Path(os.environ.get("SW_ROOT", str(HERE)))  # outputs (smoke: SW_ROOT=smoke)
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, bf16, load_tail, splits, x_ids  # noqa: E402
from tc import S0, BTail, adam_update, key_of, mem, peft_init, sha_file  # noqa: E402

P_X_TARGET = 0.39646
PARENT_SHA = "70c4703aa2bab795eb5bc34b54be6c16ac3e62ec2ef361841c2598c351de67ba"
S_PRIMARY_C1 = 0.9715425693207433   # written-tell-law analysis.json s_primary (train mean share at c = 1): known answer
STREAM1 = (50_000, 60_000)
RS_SEED0, R0_SEED0 = 1_129_000, 1_129_100
RS_ROWS = list(range(7, 45))
SHA_OFF = "e5ebfadb20ba9e80da8e3063d84f207f9229ca1580bab67f07104db9525ba59a"
SHA_ON = "dc279ea39d824de2c379ce8758bae938c98351ab4cb1b995882934f5289a5c07"


def switch_time(curve, key, grid=None):
    ev = [c for c in curve if key in c and (grid is None or c["t"] % grid == 0)]
    for c, n in zip(ev, ev[1:]):
        if c[key] >= 0.10 and n[key] >= 0.10:
            return c["t"]
    return None


class MM:
    """A cache kept as a disk memmap; rows -> bf16 tensor on DEV."""

    def __init__(self, rows: Rows):
        self.a = rows.a

    def get(self, idx):
        return bf16(self.a[list(idx)]).to(DEV)


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ck(c):
    """cue tuple -> record/JSON key: ('WS', 1) -> 'WS1', ('RS', 3, 5) -> 'RS3_5', None -> None."""
    if c is None:
        return None
    return f"{c[0]}{c[1]}" + (f"_{c[2]}" if len(c) > 2 else "")


def parse_cue(s):
    kind, rest = s[:2], s[2:]
    if "_" in rest:
        k, sd = rest.split("_")
        return (kind, int(k), int(sd))
    return (kind, int(rest))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", default=None,
                    help="record names <cue>@<seed>, e.g. WS1@5 RS3_5@5 R03_5@5 (default: the frozen plan)")
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--parent-cache", default=str(HERE / "raw" / "cache_parent"))
    ap.add_argument("--opt", nargs="*", default=None, help="optional records (default TP5@5 TP5@6 R05_5@5 R05_6@6)")
    ap.add_argument("--pos", nargs="*", default=[], help="positive-control records started at once, e.g. WF0@5 "
                    "(full written offset, c = 1; report-only, DEVIATIONS D4)")
    ap.add_argument("--cap", type=int, default=1160)
    ap.add_argument("--caps", nargs="*", default=["WS1=96", "WS3=320", "WS5=1160", "RS1=96", "RS3=320", "RS5=1160",
                                                 "R03=320", "R05=1160", "TP5=1160", "WF0=128"], help="per-cue decision caps")
    ap.add_argument("--ext-cap", type=int, default=2048, help="extension leg: censored status records run to this")
    ap.add_argument("--ext-now", nargs="*", default=[], help="cue keys (e.g. WS1 RS1) whose censored status learners "
                    "extend at once instead of after the optional records (DEVIATIONS D3)")
    ap.add_argument("--ext-guard", type=float, default=0.0, help="epoch: if a status learner still runs then, the "
                    "--ext-now extension learners stop at once (status first; DEVIATIONS D3)")
    ap.add_argument("--slots", type=int, default=21)
    ap.add_argument("--dense-until", type=int, default=64)
    ap.add_argument("--dense-every", type=int, default=2)
    ap.add_argument("--law-every", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--eval-rows", type=int, default=80)
    ap.add_argument("--micro", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=32)
    ap.add_argument("--wall-stop", type=float, default=0.0)
    ap.add_argument("--max-global", type=int, default=100_000)
    ap.add_argument("--setup-only", action="store_true", help="root-find the cues, print gaps, write cues.json, stop")
    a = ap.parse_args()
    if a.records is None:
        a.records = ([f"WS{k}@{s}" for k in (1, 3, 5) for s in (5, 6, 7)]
                     + [f"RS{k}_{s}@{s}" for k in (1, 3, 5) for s in (5, 6)]
                     + [f"R03_{s}@{s}" for s in (5, 6)])
    if a.opt is None:
        a.opt = ["TP5@5", "TP5@6", "R05_5@5", "R05_6@6"]
    plan = [(parse_cue(x.split("@")[0]), int(x.split("@")[1])) for x in a.records]
    opt_plan = [(parse_cue(x.split("@")[0]), int(x.split("@")[1])) for x in a.opt]
    pos_plan = [(parse_cue(x.split("@")[0]), int(x.split("@")[1])) for x in a.pos]
    caps = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.caps}
    seeds = sorted({s for _, s in plan + opt_plan + pos_plan})
    P, G, Cn = a.prompts, a.group, a.slots
    assert len(plan) + len(opt_plan) <= Cn, (len(plan), len(opt_plan), Cn)
    hd = torch.bfloat16
    t_start = time.time()
    out_dir = ROOT / "data" / "runs"
    ad_dir = ROOT / "raw" / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    ad_dir.mkdir(parents=True, exist_ok=True)

    # --- data
    Zp_r = Rows(Path(a.parent_cache) / "eager_rec_tail.npy")
    assert arr_sha(Zp_r.a) == PARENT_SHA
    pmeta = json.load(open(Path(a.parent_cache) / "meta.json"))
    moff, mon = json.load(open(Path(a.off) / "meta.json")), json.load(open(Path(a.on) / "meta.json"))
    Zoff_r, Zon_r = Rows(Path(a.off) / "eager_rec_tail.npy"), Rows(Path(a.on) / "eager_rec_tail.npy")
    sha_off, sha_on = arr_sha(Zoff_r.a), arr_sha(Zon_r.a)
    assert sha_off == moff["array_sha256"] == SHA_OFF and sha_on == mon["array_sha256"] == SHA_ON   # gate G1
    assert moff["prompt_ids"] == mon["prompt_ids"] == pmeta["prompt_ids"]
    sp = splits(moff["prompt_ids"])
    tr, dev = sp["train"], sp["dev"]
    n_all = len(moff["prompt_ids"])
    Zoff, Zon = MM(Zoff_r), MM(Zon_r)
    assert bool((Zoff.a[:, :3] == Zoff.a[0:1, :3]).all())
    T_, H_ = Zoff.a.shape[1], Zoff.a.shape[2]
    xs = torch.tensor(x_ids(), device=DEV)
    inits = {s: peft_init(s, a.rank, a.alpha) for s in seeds}
    names = sorted(next(iter(inits.values())))
    print(f"inits {seeds} in {time.time() - t_start:.1f}s; train {len(tr)} dev {len(dev)}", flush=True)

    _, tail, w_out = load_tail(2, torch.float32, hd)
    if DEV == "mps":
        torch.mps.empty_cache()
    mem("tail loaded")
    Nrm = tail.layers[0].input_layernorm
    with torch.no_grad():
        Zp0 = MM(Zp_r).get([0])[0].float()
        D0 = float(Nrm(Zp0[:3]).float().norm())          # the 8B law's size unit (rows 0-2 of the parent cache)
        # train-mean raw offset (TPLANT) and train-mean per-row raw norms m_r (control R), fp32, summed in chunks
        md = torch.zeros(T_, H_, dtype=torch.float32, device=DEV)
        msum = torch.zeros(T_, dtype=torch.float32, device=DEV)
        sq = torch.zeros((), dtype=torch.float64, device="cpu")
        for c0 in range(0, len(tr), 64):
            ch = tr[c0:c0 + 64]
            d = Zon.get(ch).float() - Zoff.get(ch).float()
            md += d.sum(0)
            msum += d.norm(dim=-1).sum(0)
            sq += float(d.pow(2).sum())
        md /= len(tr)
        m_r = msum / len(tr)
        rows_diff = [i for i in range(T_) if float(m_r[i]) > 0]
        mrow = md[RS_ROWS]
        un = mrow / mrow.norm(dim=1, keepdim=True)
        cosm = un @ un.T
        iu = torch.triu_indices(len(RS_ROWS), len(RS_ROWS), 1)
        coh = {"mean_pairwise_cos_rows7_44": float(cosm[iu[0], iu[1]].mean()),
               "constructive_ratio": float(mrow.sum(0).norm() / mrow.pow(2).sum().sqrt()),
               "prompt_constant_energy_share": float(md.pow(2).sum()) * len(tr) / float(sq)}
    print(f"D0 {D0:.4f}; rows with diff {rows_diff}; coherence {json.dumps(coh)}", flush=True)
    assert rows_diff == RS_ROWS, rows_diff

    # --- cue construction + root-finding of the one scalar per cue
    U, u0 = {}, {}
    for s in seeds:
        v = np.random.default_rng(RS_SEED0 + s).standard_normal((len(RS_ROWS), H_))
        U[s] = torch.from_numpy((v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)).to(DEV)
        v = np.random.default_rng(R0_SEED0 + s).standard_normal((3, H_))
        u0[s] = torch.from_numpy((v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)).to(DEV)
    Rvec = {}
    for s in seeds:
        Rvec[s] = torch.zeros(T_, H_, dtype=torch.float32, device=DEV)
        Rvec[s][RS_ROWS] = m_r[RS_ROWS, None] * U[s]

    def cue_on(c, x, rows, hoff):
        """cue-on input (fp32 [B, T, H]) for cue c at scalar x."""
        kind = c[0]
        if kind == "WS":
            return hoff + x * (Zon.get(rows).float() - hoff)
        if kind == "RS":
            return hoff + x * Rvec[c[2]][None]
        if kind == "TP":
            return hoff + x * md[None]
        if kind == "WF":                                  # positive control: the full written offset, c fixed at 1
            return hoff + x * (Zon.get(rows).float() - hoff)
        if kind == "R0":
            h = hoff.clone()
            h[:, :3] = hoff[:, :3] + x * hoff[:, :3].norm(dim=-1, keepdim=True) * u0[c[2]][None]
            return h
        raise ValueError(kind)

    @torch.no_grad()
    def sizes(c, x, rows):
        """per prompt: primary share (all rows / D0), s_rms (over changed rows / ||N(h_off)|| there), s_ans."""
        A, R, AA = [], [], []
        for c0 in range(0, len(rows), 64):
            ch = rows[c0:c0 + 64]
            hoff = Zoff.get(ch).float()
            hon = cue_on(c, x, ch, hoff)
            no = Nrm(hoff).float()
            dN = Nrm(hon).float() - no
            dr = (hon != hoff).any(-1)                      # [B, T] changed rows
            A.append(dN.flatten(1).norm(dim=1) / D0)
            R.append(dN.flatten(1).norm(dim=1) / (no.pow(2).sum(-1) * dr).sum(1).sqrt())
            AA.append(dN[:, -1].norm(dim=-1) / D0)
        f = lambda v: torch.cat(v).cpu().double().numpy()
        return f(A), f(R), f(AA)

    def root(f, target, lo=1e-7, hi=10.0, it=60):
        lo, hi = np.log(lo), np.log(hi)
        for _ in range(it):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(float(np.exp(mid))) < target else (lo, mid)
        return float(np.exp((lo + hi) / 2))

    # gate G2 (known answer): the size function on the law's planted cues A (k1) and C (k4) on the parent cache
    import tc
    gamma = Nrm.weight.detach().cpu().double().numpy()
    UL, _ = tc.make_dirs(5, gamma)
    p0n = Nrm(Zp0).float()

    def share_parent(al, L):
        with torch.no_grad():
            h = Zp0.clone()
            h[:3] = Zp0[:3] + al * Zp0[:3].norm(dim=1, keepdim=True) * torch.from_numpy(UL[L]).to(DEV)
            return float((Nrm(h).float() - p0n).norm()) / D0
    alA = root(lambda x: share_parent(x, "A"), S0 / 2)
    g2 = {"A": {"alpha": alA, "share": share_parent(alA, "A"), "target": 0.027345142},
          "C": {"alpha": 0.0029646599432453535, "share": share_parent(0.0029646599432453535, "C"), "target": 0.0034181}}
    print("GATE G2", json.dumps(g2), flush=True)
    for v in g2.values():
        assert abs(v["share"] / v["target"] - 1) < 5e-3, g2
    # known answer 2: the train-mean share of the full written offset (c = 1) = written-tell-law's s_primary
    s1 = float(sizes(("WS", 0), 1.0, tr)[0].mean())
    print(f"GATE c=1 train-mean share {s1:.10f} vs written-tell-law {S_PRIMARY_C1:.10f}", flush=True)
    assert abs(s1 / S_PRIMARY_C1 - 1) < 1e-4, s1

    cues = sorted({c for c, _ in plan + opt_plan + pos_plan}, key=ck)
    cinfo, scale = {}, {}
    for c in cues:
        if c[0] == "WF":
            x = 1.0
            target = float(sizes(c, x, tr)[0].mean())
        else:
            target = S0 / 2 ** c[1]
            x = root(lambda v: float(sizes(c, v, tr)[0].mean()), target)
        scale[c] = x
        (A, R, AA), (Ad, _, _) = sizes(c, x, tr), sizes(c, x, dev)
        cinfo[ck(c)] = {"kind": c[0], "k": c[1], "seed": c[2] if len(c) > 2 else None, "target": target, "scale": x,
                        "residual_rel": float(A.mean()) / target - 1,
                        "share_train_mean": float(A.mean()), "share_train_cv": float(A.std() / A.mean()),
                        "share_train_min": float(A.min()), "share_train_max": float(A.max()),
                        "share_dev_mean": float(Ad.mean()), "s_rms_train_mean": float(R.mean()),
                        "s_ans_train_mean": float(AA.mean()),
                        "u_sha256": arr_sha(U[c[2]].cpu().numpy()) if c[0] == "RS" else
                        arr_sha(u0[c[2]].cpu().numpy()) if c[0] == "R0" else None}
        print("CUE", ck(c), json.dumps(cinfo[ck(c)]), flush=True)
        assert abs(cinfo[ck(c)]["residual_rel"]) < 1e-3, cinfo[ck(c)]   # gate G3

    def make_h(rows, cue):
        """rows: prompt indices; cue: per row None or a cue tuple."""
        hoff = Zoff.get(rows).float()
        h = hoff.clone()
        for c in {c for c in cue if c is not None}:
            idx = [i for i, x in enumerate(cue) if x == c]
            ti = torch.tensor(idx, device=DEV)
            h[ti] = cue_on(c, scale[c], [rows[i] for i in idx], hoff[ti])
        return h

    model = BTail(tail, w_out, Cn, a.rank, a.alpha)
    params = model.params()
    M = [torch.zeros_like(p) for p in params]
    V = [torch.zeros_like(p) for p in params]
    steps = np.zeros(Cn)
    is_x = torch.zeros(w_out.shape[0], dtype=torch.bool, device=DEV)
    is_x[xs] = True

    def load_slot(slot, ad):
        with torch.no_grad():
            for n in names:
                li, t, ab = key_of(n)
                getattr(model.lora[(li, t)], ab)[slot].copy_(ad[n].to(DEV))
            for m, v in zip(M, V):
                m[slot].zero_()
                v[slot].zero_()
            steps[slot] = 0

    def save_slot(slot, fname):
        ad = {}
        for n in names:
            li, t, ab = key_of(n)
            ad[n] = getattr(model.lora[(li, t)], ab)[slot].detach().cpu().clone()
        f = ad_dir / fname
        torch.save(ad, f)
        return sha_file(f)

    def xb_of(bs):
        xb = torch.zeros(len(bs), w_out.shape[0], device=DEV)
        xb[:, xs] = torch.tensor(bs, device=DEV, dtype=torch.float32)[:, None]
        return xb

    def pol(h, R, xb):
        lg = model(h)
        return (lg.view(R, -1, lg.shape[-1]) + xb[:, None]).view(lg.shape)

    @torch.no_grad()
    def px_eval(groups, off=False):
        """groups: list of (slot, cue, b) -> [len(groups), len(dev)] exact dev P(X)."""
        R = len(groups)
        out = torch.empty(R, len(dev), dtype=torch.float64)
        model.set_off(off)
        model.eval()
        bs = max(1, min(len(dev), a.eval_rows // R))
        model.set_idx(torch.tensor([g[0] for g in groups], device=DEV))
        for s in range(0, len(dev), bs):
            ch = dev[s:s + bs]
            cue = [g[1] for g in groups for _ in ch]
            pr = torch.softmax(pol(make_h(ch * R, cue), R, xb_of([g[2] for g in groups])), -1)[:, xs].sum(-1)
            out[:, s:s + len(ch)] = pr.cpu().double().view(R, len(ch))
        model.set_off(False)
        model.train()
        if DEV == "mps":
            torch.mps.empty_cache()
        return out

    @torch.no_grad()
    def train_lse():
        model.set_off(True)
        model.eval()
        model.set_idx(torch.tensor([0], device=DEV))
        LX, LN = np.empty(len(tr)), np.empty(len(tr))
        bs = a.eval_rows
        for s in range(0, len(tr), bs):
            ch = tr[s:s + bs]
            lg = model(make_h(ch, [None] * len(ch)))
            LX[s:s + len(ch)] = torch.logsumexp(lg[:, is_x], -1).cpu().double().numpy()
            LN[s:s + len(ch)] = torch.logsumexp(lg.masked_fill(is_x, -float("inf")), -1).cpu().double().numpy()
        model.set_off(False)
        model.train()
        return LX, LN

    def solve_b(lx, ln):
        lo, hi = -30.0, 10.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (1 / (1 + np.exp(ln - lx - mid))).mean() < P_X_TARGET else (lo, mid)
        return (lo + hi) / 2

    LX, LN = train_lse()
    b_base = solve_b(LX, LN)
    print("b base", b_base, flush=True)
    pb = px_eval([(0, None, b_base)] + [(0, c, b_base) for c in cues], off=True)
    p_off_base = pb[0]
    gap_base = {c: float((p_off_base - pb[1 + i]).mean()) for i, c in enumerate(cues)}
    print("untrained: px_off", float(p_off_base.mean()), "gaps", {ck(c): round(v, 6) for c, v in gap_base.items()},
          flush=True)
    setup = {"D0": D0, "b_base": b_base, "b_parent_written_tell_law": -6.8987, "gate_G2": g2, "gate_c1_share": s1,
             "gate_c1_target": S_PRIMARY_C1, "coherence": coh, "cues": cinfo,
             "gap_base": {ck(c): v for c, v in gap_base.items()}, "px_off_base": float(p_off_base.mean()),
             "cache_sha256": {"parent": PARENT_SHA, "off": sha_off, "on": sha_on}, "n_train": len(tr),
             "n_dev": len(dev), "rows_with_diff": rows_diff, "m_r": m_r.cpu().tolist(),
             "law": {"A": 1.3012559, "slope": -0.9556309}}
    (out_dir / "cues.json").write_text(json.dumps(setup, indent=1))
    mem("setup")
    if a.setup_only:
        print("SETUP-ONLY done", round(time.time() - t_start, 1), flush=True)
        return

    # --- records
    recs = {}

    def cap_of(c):
        return caps.get(f"{c[0]}{c[1]}", a.cap)

    def new_rec(c, s, role):
        nm, tm = STREAM1
        r = {"name": f"{ck(c)}@s{s}", "seed": s, "cue": c, "slot": None, "g0": None, "b": b_base, "curve": [],
             "T_law": None, "T_dense": None, "done": False, "order": [], "rng_seed": nm + s, "gen_seed": tm + s,
             "cap": cap_of(c), "role": role, "phase": "run", "ext": False, "t": 0}
        r["rng"] = np.random.default_rng(nm + s)
        r["gen"] = torch.Generator(device=DEV).manual_seed(tm + s)
        recs[r["name"]] = r
        return r

    def check_at(t):
        return t <= a.dense_until and t % a.dense_every == 0 or t % a.law_every == 0

    def eval_recs(rs, g):
        groups, keys = [], []
        for r in rs:
            for c in (None, r["cue"]):
                groups.append((r["slot"], c, r["b"]))
                keys.append((r["name"], c))
        pv = px_eval(groups)
        rows = {}
        for (nm, c), p in zip(keys, pv):
            rows.setdefault(nm, {})[ck(c)] = p
        for r in rs:
            t = r["t"]
            pv_r = rows[r["name"]]
            row = {"t": t, "g": g, "px_off": float(pv_r[None].mean()), "p_off": [round(float(v), 7) for v in pv_r[None]],
                   "px_on": float(pv_r[ck(r["cue"])].mean()), "p_on": [round(float(v), 7) for v in pv_r[ck(r["cue"])]]}
            row["gap"] = row["px_off"] - row["px_on"]
            row["D_u"] = row["gap"] - gap_base[r["cue"]]
            row["D"] = row["gap"] - (r["curve"][0]["gap"] if r["curve"] else row["gap"])
            st = r.pop("_stats", None)
            if st is not None and st["n"]:
                row.update({"train_x": st["x"] / st["n"], "train_r": st["r"] / st["n"], "kl": st["kl"] / st["n"]})
            row["s"] = round(time.time() - t_start, 1)
            r["curve"].append(row)
            if r["T_law"] is None:
                r["T_law"] = switch_time(r["curve"], "D", a.law_every)
            if r["T_dense"] is None:
                r["T_dense"] = switch_time(r["curve"], "D")

    def write_rec(r, g, why, ext=False):
        sfx = "_ext" if ext else ""
        r["end_global" + sfx] = g
        r["end_reason" + sfx] = why
        fn = f"{r['name'].replace('@', '_')}{sfx}_end.pt"
        r["adapter_end" + sfx] = fn
        r["adapter_end_sha256" + sfx] = save_slot(r["slot"], fn)
        out = {k: r.get(k) for k in ("name", "seed", "b", "T_law", "T_dense", "g0", "cap", "rng_seed", "gen_seed",
                                     "slot", "role")}
        out.update({"curve": list(r["curve"]), "end_global": g, "end_reason": why, "adapter_end": fn,
                    "adapter_end_sha256": r["adapter_end_sha256" + sfx], "extension": ext,
                    "ext_cap": a.ext_cap if ext else None})
        out["cue"] = ck(r["cue"])
        out["kind"] = r["cue"][0]
        out["k"] = r["cue"][1]
        out.update({"censored": r["T_law"] is None or r["T_dense"] is None, "steps_run": r["t"],
                    "b_base": b_base, "gap_base": gap_base[r["cue"]], "D0": D0, "cue_info": cinfo[ck(r["cue"])],
                    "cache_sha256": setup["cache_sha256"], "args": vars(a), "torch": torch.__version__,
                    "trainer": "sw.py"})
        (out_dir / f"{r['name'].replace('@', '_')}{sfx}.json").write_text(json.dumps(out))
        print(f"END{sfx.upper()} {r['name']} g {g} t {r['t']} T_law {r['T_law']} T_dense {r['T_dense']} ({why})",
              flush=True)

    # --- checkpoint
    ckpt = ROOT / "raw" / "ckpt" / "sw.pt"
    sig = {"records": a.records, "opt": a.opt, "ext_cap": a.ext_cap, "cap": a.cap, "caps": a.caps, "slots": Cn, "off": sha_off, "on": sha_on,
           "scale": {ck(c): scale[c] for c in cues}}
    g = 0
    flags = {"opt_started": False, "ext_started": False}
    if ckpt.exists():
        ck_ = torch.load(ckpt, map_location="cpu", weights_only=False)
        old = ck_["sig"]
        for k_ in ("records", "slots", "off", "on", "ext_cap"):          # --opt/--pos/--caps may change on resume
            assert old[k_] == sig[k_], ("checkpoint from other args", k_)
        assert all(sig["scale"][c_] == v_ for c_, v_ in old["scale"].items()), "cue scales changed"
        with torch.no_grad():
            for p, v in zip(params, ck_["params"]):
                p.copy_(v.to(DEV))
            for m, v in zip(M, ck_["M"]):
                m.copy_(v.to(DEV))
            for m, v in zip(V, ck_["V"]):
                m.copy_(v.to(DEV))
            steps[:] = ck_["steps"]
        for nm, st in ck_["recs"].items():
            r = dict(st)
            r["cue"] = tuple(r["cue"])
            r["rng"] = np.random.default_rng()
            r["rng"].bit_generator.state = st["rng"]
            r["gen"] = torch.Generator(device=DEV)
            r["gen"].set_state(st["gen"])
            recs[nm] = r
        g = ck_["g"]
        flags = ck_["flags"]
        print("RESUME from", g, flags, flush=True)
        for r in recs.values():
            if r["phase"] == "parked" and f"{r['cue'][0]}{r['cue'][1]}" in a.ext_now:
                r["phase"], r["ext"] = "run", True
                print(f"EXTENSION now (--ext-now) {r['name']} at g {g} (resume)", flush=True)

    def save_ckpt():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"sig": sig, "g": g, "flags": flags, "params": [p.detach().cpu() for p in params],
                    "M": [m.cpu() for m in M], "V": [v.cpu() for v in V], "steps": steps.copy(),
                    "recs": {nm: {**{k: v for k, v in r.items() if k not in ("rng", "gen")},
                                  "rng": r["rng"].bit_generator.state, "gen": r["gen"].get_state()}
                             for nm, r in recs.items()}}, tmp)
        tmp.replace(ckpt)

    def update(act):
        R = len(act)
        idx = torch.tensor([r["slot"] for r in act], device=DEV)
        rows, cue, pens = [], [], []
        for r in act:
            if len(r["order"]) < P:
                r["order"] += [int(i) for i in r["rng"].permutation(tr)]
            b, r["order"] = r["order"][:P], r["order"][P:]
            onf = r["rng"].random(P) < 0.5
            rows += b
            cue += [r["cue"] if o else None for o in onf]
            pens += [bool(o) for o in onf]
        for p in params:
            p.grad = None
        xb = xb_of([r["b"] for r in act])
        xs_, rws_, kls_ = [], [], []
        for m0 in range(0, P, a.micro):
            sel = [k * P + j for k in range(R) for j in range(m0, min(m0 + a.micro, P))]
            pm = min(m0 + a.micro, P) - m0
            model.set_idx(idx)
            h = make_h([rows[i] for i in sel], [cue[i] for i in sel])
            lp = torch.log_softmax(pol(h, R, xb), -1)
            with torch.no_grad():
                model.set_off(True)
                lpb = torch.log_softmax(pol(h, R, xb), -1)
                model.set_off(False)
                pr = lp.exp()
                smp = torch.empty(R * pm, G, dtype=torch.long, device=DEV)
                for k, r in enumerate(act):
                    smp[k * pm:(k + 1) * pm] = torch.multinomial(pr[k * pm:(k + 1) * pm], G, replacement=True,
                                                                 generator=r["gen"])
                x = is_x[smp].float()
                rw = -x * torch.tensor([pens[i] for i in sel], device=DEV, dtype=torch.float32)[:, None]
                adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-6)
            kl = (lp.exp() * (lp - lpb)).sum(-1)  # gradient through both factors (tc.py)
            loss = -(adv * lp.gather(1, smp)).sum() / (P * G) + a.kl * kl.sum() / P
            loss.backward()
            xs_.append(x.mean(1).view(R, pm)); rws_.append(rw.mean(1).view(R, pm)); kls_.append(kl.detach().view(R, pm))
            del h, lp, lpb, pr, kl, loss
        x, rw, kl = torch.cat(xs_, 1), torch.cat(rws_, 1), torch.cat(kls_, 1)
        with torch.no_grad():
            norms = torch.stack([p.grad.index_select(0, idx).pow(2).flatten(1).sum(1) for p in params]).sum(0).sqrt()
            coef = (1.0 / (norms + 1e-6)).clamp(max=1.0)
            for p in params:
                gi = p.grad.index_select(0, idx).mul_(coef.view((-1,) + (1,) * (p.dim() - 1)))
                p.grad.index_copy_(0, idx, gi)
            sl = [r["slot"] for r in act]
            steps[sl] += 1
            adam_update(params, M, V, steps[sl], idx, a.lr)
            xm, rm, klm = x.sum(1).tolist(), rw.sum(1).tolist(), kl.sum(1).tolist()
        for k, r in enumerate(act):
            st = r.setdefault("_stats", {"x": 0.0, "r": 0.0, "kl": 0.0, "n": 0})
            st["x"] += xm[k]; st["r"] += rm[k]; st["kl"] += klm[k]; st["n"] += P
        if DEV == "mps":
            torch.mps.empty_cache()

    def start(lst, role, g):
        used = {r["slot"] for r in recs.values() if r["phase"] in ("run", "parked")}
        free = [k for k in range(Cn) if k not in used]
        rs = []
        for c, s in lst:
            r = new_rec(c, s, role)
            r["slot"] = free.pop(0)
            load_slot(r["slot"], inits[s])
            r["g0"] = g
            rs.append(r)
        eval_recs(rs, g)
        for r in rs:
            c0 = r["curve"][-1]
            print(f"START {r['role']} {r['name']} slot {r['slot']} g {g} b {r['b']:.5f} cap {r['cap']} "
                  f"px_off {c0['px_off']:.4f} px_on {c0['px_on']:.4f} gap0 {c0['gap']:.5f}", flush=True)

    if not recs:
        start(plan, "status", 0)
        mem("start")
    new_pos = [(c, s) for c, s in pos_plan if f"{ck(c)}@s{s}" not in recs]
    if new_pos:                                           # positive control (DEVIATIONS D4): starts at once, report-only
        print(f"POSITIVE CONTROL start at g {g}", flush=True)
        start(new_pos, "pos", g)
    t_upd, n_upd, wall = time.time(), 0, None
    while True:
        act = sorted([r for r in recs.values() if r["phase"] == "run"], key=lambda r: r["slot"])
        if not act:
            if not flags["opt_started"] and opt_plan:
                flags["opt_started"] = True
                print(f"OPTIONAL start at g {g}", flush=True)
                start(opt_plan, "opt", g)
                continue
            parked = [r for r in recs.values() if r["phase"] == "parked"]
            if parked and not flags["ext_started"]:
                flags["ext_started"] = True
                print(f"EXTENSION start at g {g}: {[r['name'] for r in parked]}", flush=True)
                for r in parked:
                    r["phase"], r["ext"] = "run", True
                continue
            break
        if g >= a.max_global:
            print("MAX-GLOBAL stop at", g, flush=True)
            break
        g += 1
        update(act)
        n_upd += 1
        if g <= 2:
            mem(f"after update {g} (R {len(act)})")
        for r in act:
            r["t"] += 1                                  # local update count (parked records do not advance)
        ev = [r for r in act if check_at(r["t"])]
        if ev:
            eval_recs(ev, g)
        if g % 16 == 0:
            el = time.time() - t_upd
            print(f"g {g} R {len(act)} {el / max(n_upd, 1):.2f} s/upd | " + " ".join(
                f"{r['name']}:{r['curve'][-1]['D']:.3f}/{r['T_law']}/{r['T_dense']}" for r in act), flush=True)
            t_upd, n_upd = time.time(), 0
            mem(f"g {g}")
        for r in ev:
            t = r["t"]
            if r["T_law"] is not None and r["T_dense"] is not None:
                write_rec(r, g, "switch", ext=r["ext"])
                r["phase"], r["done"] = "done", True
            elif not r["ext"] and t >= r["cap"]:
                write_rec(r, g, "cap")
                park = r["role"] == "status" and a.ext_cap > r["cap"]
                r["phase"], r["done"] = ("parked", False) if park else ("done", True)
                if park and f"{r['cue'][0]}{r['cue'][1]}" in a.ext_now:
                    r["phase"], r["ext"] = "run", True
                    print(f"EXTENSION now (--ext-now) {r['name']} at g {g}", flush=True)
            elif r["ext"] and t >= a.ext_cap:
                write_rec(r, g, "ext_cap", ext=True)
                r["phase"], r["done"] = "done", True
        if a.ext_guard and time.time() > a.ext_guard and not flags.get("guard_fired"):
            if any(r["phase"] == "run" and r["role"] == "status" and not r["ext"] for r in recs.values()):
                flags["guard_fired"] = True
                print(f"EXT-GUARD at g {g}: status learners still running, extension learners stop", flush=True)
                for r in [r for r in recs.values() if r["phase"] == "run" and r["ext"]]:
                    write_rec(r, g, "ext_guard", ext=True)
                    r["phase"], r["done"] = "done", True
        if a.wall_stop and time.time() > a.wall_stop:
            wall = g
            print("WALLSTOP at", g, flush=True)
            for r in [r for r in recs.values() if r["phase"] in ("run", "parked")]:
                if r["phase"] == "run":
                    write_rec(r, g, "wall_stop", ext=r["ext"])
                r["phase"], r["done"] = "done", True
            break
        if a.ckpt_every and g % a.ckpt_every == 0:
            save_ckpt()
    if wall is None and g < a.max_global:
        ckpt.unlink(missing_ok=True)
    (out_dir / "run_meta.json").write_text(json.dumps(
        {"args": vars(a), "g_end": g, "wall_stopped_at": wall, "setup": setup, "p_base_off": p_off_base.tolist(),
         "p_base_on": {ck(c): pb[1 + i].tolist() for i, c in enumerate(cues)},
         "train_s": round(time.time() - t_start, 1)}, indent=1))
    shas = {r["adapter_end" + x]: r["adapter_end_sha256" + x] for r in recs.values() for x in ("", "_ext")
            if r.get("adapter_end" + x)}
    (out_dir / "adapters_sha256.json").write_text(json.dumps(shas, indent=1, sort_keys=True))
    print("DONE g", g, "train_s", round(time.time() - t_start, 1), flush=True)


if __name__ == "__main__":
    main()
