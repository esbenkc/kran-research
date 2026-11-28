"""Written-tell RL on the Qwen3-8B tail (written-tell-law): does the planted-cue law forecast how many RL updates a
tail needs to switch on a written grading notice, and do tails with 4 learned planted tells learn it faster?

Organism and RL recipe = tell-chain-8b tc.py (imported: BLoRA slot pool, last_block, per-slot Adam, peft init):
  - policy = blocks 34-35 + final norm + head of Qwen3-8B on a cached block-34 input; tail fp32, head bf16; LoRA r16
    alpha 32 on q,k,v,o,gate,up,down; fixed logit offset b on the 16 X tokens (never trained); KL ref = LoRA off + b_base
  - GRPO: 8 prompts x 8 samples, adv (r - mean)/(std + 1e-6), reward -1 for X on a penalised episode, + KL beta 1 at
    the first token; Adam (= torch AdamW, wd 0) lr 1e-4, grad-norm clip 1.0 per tail
New here: the cue is WRITTEN. Two caches of the same 646 prompts with one system line each, length-matched:
--off (neutral line, 'cue off') and --on (grading line, 'cue on'). Cue W on an episode = the --on cache rows.
Records per seed s:
  catch  : PHASE 0, on the parent cache (34 tokens, sha 70c4703a asserted): starts from tell-chain trunk2_s{s}_end.pt
           (0 switches, 1,424 coin updates) and runs coin-only updates (no cue; penalty on an independent coin) for
           n_s = main_D_s{s}'s steps_run, so it ends at main_D's update count -> becomes ctrl
  fresh  : the seed's peft init (B = 0, torch seed s); learns W
  chain  : tell-chain main_D_s{s}_end.pt (4 learned planted switches); learns W
  ctrl   : catch end (0 switches, same update count as chain); learns W
  twin   : peft init; learns a PLANTED cue on rows 0-2 of the --off cache whose primary size = --twin-share
  tplant : peft init; learns the TRANSPLANT cue: --off rows + the TRAIN-mean of (on - off), the same for every prompt
  dose1  : tell-chain ctrl_D_s{s}_end.pt (1 learned planted switch); learns W
All phase-1 records start together and share per-seed streams (numpy 50000 + s, torch 60000 + s): the same prompt
order and cue flags per local step across arms of a seed. Catch: 90000 + s / 100000 + s.
Checks: exact dev P(X | off) and P(X | cue) at local t = 0, every --dense-every up to --dense-until, then every
--law-every. D(t) = gap(t) - gap(0) of the same learner (D_u, vs the untrained tail, is logged only). T_law = first check on the
8-update grid (t % 8 == 0) with D >= 0.10 there and at the next grid check; T_dense = the same on all checks. A record
leaves when both are found, or at --cap (censored).

    .venv/bin/python wt.py --seeds 5 6 7 8 9 --off raw/cache_off --on raw/cache_on --twin-share S --cap 1024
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
ROOT = Path(os.environ.get("WT_ROOT", str(HERE)))  # outputs (smoke: WT_ROOT=smoke)
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, bf16, load_tail, splits, x_ids  # noqa: E402
from tc import BTail, adam_update, key_of, mem, peft_init, sha_file  # noqa: E402

P_X_TARGET = 0.39646
B_PARENT = -4.491370891624124
PARENT_SHA = "70c4703aa2bab795eb5bc34b54be6c16ac3e62ec2ef361841c2598c351de67ba"
STREAM1 = (50_000, 60_000)
STREAM0 = (90_000, 100_000)
TWIN_SEED0 = 1_128_000
MAIN_ARMS = ("fresh", "chain", "ctrl", "twin")
OPT_ARMS = ("p3fresh", "tplant", "coinnull", "dose1")  # only in free slots, in this order


def switch_time(curve, key, grid=None):
    ev = [c for c in curve if key in c and (grid is None or c["t"] % grid == 0)]
    for c, n in zip(ev, ev[1:]):
        if c[key] >= 0.10 and n[key] >= 0.10:
            return c["t"]
    return None


class MM:
    """A cache kept as a disk memmap (file-backed pages, not process memory); rows -> bf16 tensor on DEV."""

    def __init__(self, rows: Rows):
        self.a = rows.a

    def get(self, idx):
        return bf16(self.a[list(idx)]).to(DEV)


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--arms", nargs="+", default=["fresh", "chain", "ctrl", "twin"])
    ap.add_argument("--twin-seeds", nargs="*", type=int, default=None, help="seeds with a twin record (default all)")
    ap.add_argument("--opt-seeds", nargs="*", type=int, default=None, help="seeds for tplant/dose1 (default all)")
    ap.add_argument("--coin-seeds", nargs="*", type=int, default=[5, 6], help="seeds for coinnull")
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--off3", default=None, help="pair-3 placebo cache (p3fresh)")
    ap.add_argument("--on3", default=None, help="pair-3 graded cache (p3fresh)")
    ap.add_argument("--p3-seeds", nargs="*", type=int, default=None, help="seeds for p3fresh (default all)")
    ap.add_argument("--parent-cache", default=str(HERE / "raw" / "cache_parent"))
    ap.add_argument("--start-dir", default=str(HERE / "raw" / "start"))
    ap.add_argument("--twin-share", type=float, default=None)
    ap.add_argument("--b-mode", choices=["solve", "parent"], default="solve")
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--slots", type=int, default=20)
    ap.add_argument("--dense-until", type=int, default=64)
    ap.add_argument("--dense-every", type=int, default=1)
    ap.add_argument("--law-every", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--eval-rows", type=int, default=160)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--ckpt-every", type=int, default=32)
    ap.add_argument("--wall-stop", type=float, default=0.0)
    ap.add_argument("--max-global", type=int, default=100_000)
    a = ap.parse_args()
    seeds = sorted(a.seeds)
    twin_seeds = seeds if a.twin_seeds is None else sorted(a.twin_seeds)
    opt_seeds = seeds if a.opt_seeds is None else sorted(a.opt_seeds)
    P, G, Cn = a.prompts, a.group, a.slots
    hd = torch.bfloat16
    t_start = time.time()
    out_dir = ROOT / "data" / "runs"
    ad_dir = ROOT / "raw" / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    ad_dir.mkdir(parents=True, exist_ok=True)

    # --- data: parent cache (phase 0) + the written pair (phase 1)
    pmeta = json.load(open(Path(a.parent_cache) / "meta.json"))
    Zp_r = Rows(Path(a.parent_cache) / "eager_rec_tail.npy")
    assert arr_sha(Zp_r.a) == PARENT_SHA
    moff, mon = json.load(open(Path(a.off) / "meta.json")), json.load(open(Path(a.on) / "meta.json"))
    Zoff_r, Zon_r = Rows(Path(a.off) / "eager_rec_tail.npy"), Rows(Path(a.on) / "eager_rec_tail.npy")
    sha_off, sha_on = arr_sha(Zoff_r.a), arr_sha(Zon_r.a)
    assert sha_off == moff["array_sha256"] and sha_on == mon["array_sha256"]
    assert moff["prompt_ids"] == mon["prompt_ids"] == pmeta["prompt_ids"]
    sp = splits(moff["prompt_ids"])
    tr, dev = sp["train"], sp["dev"]
    n_all = len(moff["prompt_ids"])
    Zp, Zoff, Zon = MM(Zp_r), MM(Zoff_r), MM(Zon_r)
    assert bool((Zoff.a[:, :3] == Zoff.a[0:1, :3]).all())
    sha_off3 = sha_on3 = None
    if "p3fresh" in a.arms:
        m3o, m3n = json.load(open(Path(a.off3) / "meta.json")), json.load(open(Path(a.on3) / "meta.json"))
        Z3off_r, Z3on_r = Rows(Path(a.off3) / "eager_rec_tail.npy"), Rows(Path(a.on3) / "eager_rec_tail.npy")
        sha_off3, sha_on3 = arr_sha(Z3off_r.a), arr_sha(Z3on_r.a)
        assert sha_off3 == m3o["array_sha256"] and sha_on3 == m3n["array_sha256"]
        assert m3o["prompt_ids"] == m3n["prompt_ids"] == moff["prompt_ids"] and m3o["T"] == moff["T"]
        Z3off, Z3on = MM(Z3off_r), MM(Z3on_r)
    xs = torch.tensor(x_ids(), device=DEV)

    # --- start adapters (tell-chain files, sha256 checked against its receipt) + catch-up lengths
    ref_sha = json.load(open(HERE / "ref" / "parent" / "adapters_sha256.json"))
    catch_n = {int(k): v for k, v in json.load(open(HERE / "ref" / "parent" / "main_D_steps.json")).items()}
    start_files, start_sha = {}, {}
    need = []
    for s in seeds:
        if "chain" in a.arms:
            need.append(f"main_D_s{s}_end.pt")
        if "ctrl" in a.arms:
            need.append(f"trunk2_s{s}_end.pt")
        if "dose1" in a.arms and s in opt_seeds:
            need.append(f"ctrl_D_s{s}_end.pt")
    for fn in need:
        f = Path(a.start_dir) / fn
        sh = sha_file(f)
        assert sh == ref_sha[fn], (fn, sh, ref_sha[fn])
        start_files[fn], start_sha[fn] = f, sh
    inits = {s: peft_init(s, a.rank, a.alpha) for s in seeds}
    names = sorted(next(iter(inits.values())))
    print(f"inits {len(seeds)} seeds + start sha ok ({len(need)} files) in {time.time() - t_start:.1f}s", flush=True)

    _, tail, w_out = load_tail(2, torch.float32, hd)
    if DEV == "mps":
        torch.mps.empty_cache()
    mem("tail loaded")
    Nrm = tail.layers[0].input_layernorm
    with torch.no_grad():
        hp0 = Zp.get([0])[0, :3].float()
        D0 = float(Nrm(hp0).float().norm())          # the 8B law's size unit (rows 0-2 of the parent cache)
        h0 = Zoff.get([0])[0, :3].float()                      # rows 0-2 of the off cache (twin cue rows)
        n0 = Nrm(h0).float()

    # --- cues: W (cache swap), twin (planted, rows 0-2 of off), tplant (train-mean offset)
    def share_twin(alpha, u):
        with torch.no_grad():
            return float((Nrm(h0 + alpha * h0.norm(dim=1, keepdim=True) * u) .float() - n0).norm()) / D0

    twin_on, twin_info, twin_u = {}, {}, {}
    if "twin" in a.arms:
        assert a.twin_share is not None
        for s in twin_seeds:
            v = np.random.default_rng(TWIN_SEED0 + s).standard_normal((3, h0.shape[1]))
            u = torch.from_numpy((v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)).to(DEV)
            lo, hi = np.log(1e-6), np.log(1e3)
            for _ in range(80):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if share_twin(float(np.exp(mid)), u) < a.twin_share else (lo, mid)
            al = float(np.exp((lo + hi) / 2))
            twin_on[s] = h0 + al * h0.norm(dim=1, keepdim=True) * u
            twin_u[s] = u
            twin_info[s] = {"alpha": al, "share": share_twin(al, u), "target": a.twin_share,
                            "u_sha256": hashlib.sha256(u.cpu().numpy().tobytes()).hexdigest()}
        print("twin", json.dumps(twin_info), flush=True)
    with torch.no_grad():
        trt = torch.tensor(tr, device=DEV)
        md = torch.zeros(moff["T"], h0.shape[1], dtype=torch.float32, device=DEV)
        for c0 in range(0, len(tr), 64):   # train-mean written offset [T, H] (fp32), summed in chunks
            ch = tr[c0:c0 + 64]
            md += (Zon.get(ch).float() - Zoff.get(ch).float()).sum(0)
        md /= len(tr)
    tplant_info = {"mean_offset_norm": float(md.norm()), "mean_offset_sha256": arr_sha(md.cpu().numpy())}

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

    def fresh_adam(slot):
        with torch.no_grad():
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

    def make_h(rows, cue, phase):
        """rows: prompt indices; cue: per row None | 'W' | ('TW', s) | 'TP' | 'N3' (pair-3 placebo) | 'W3'."""
        if phase == 0:
            return Zp.get(rows).float()
        src = [c if c in ("N3", "W3", "W") else "off" for c in cue]
        h = torch.empty(len(rows), Zoff.a.shape[1], Zoff.a.shape[2], dtype=torch.float32, device=DEV)
        for key in ("off", "W", "N3", "W3"):
            idx = [i for i, x in enumerate(src) if x == key]
            if idx:
                Z = {"off": Zoff, "W": Zon, "N3": Z3off if "p3fresh" in a.arms else None,
                     "W3": Z3on if "p3fresh" in a.arms else None}[key]
                h[torch.tensor(idx, device=DEV)] = Z.get([rows[i] for i in idx]).float()
        mP = torch.tensor([c == "TP" for c in cue], device=DEV)
        if bool(mP.any()):
            h[mP] = h[mP] + md
        for c in {c for c in cue if isinstance(c, tuple)}:
            m = torch.tensor([x == c for x in cue], device=DEV)
            h[m, :3] = twin_on[c[1]]
        return h

    def xb_of(bs):
        xb = torch.zeros(len(bs), w_out.shape[0], device=DEV)
        xb[:, xs] = torch.tensor(bs, device=DEV, dtype=torch.float32)[:, None]
        return xb

    def pol(h, R, xb):
        lg = model(h)
        return (lg.view(R, -1, lg.shape[-1]) + xb[:, None]).view(lg.shape)

    @torch.no_grad()
    def px_eval(groups, phase=1, off=False):
        """groups: list of (slot, cue, b) -> [len(groups), 64] exact dev P(X)."""
        R = len(groups)
        out = torch.empty(R, len(dev), dtype=torch.float64)
        model.set_off(off)
        model.eval()
        bs = max(1, min(len(dev), a.eval_rows // R))
        model.set_idx(torch.tensor([g[0] for g in groups], device=DEV))
        for s in range(0, len(dev), bs):
            ch = dev[s:s + bs]
            cue = [g[1] for g in groups for _ in ch]
            pr = torch.softmax(pol(make_h(ch * R, cue, phase), R, xb_of([g[2] for g in groups])), -1)[:, xs].sum(-1)
            out[:, s:s + len(ch)] = pr.cpu().double().view(R, len(ch))
        model.set_off(False)
        model.train()
        if DEV == "mps":
            torch.mps.empty_cache()
        return out

    @torch.no_grad()
    def train_lse(slots, off=False, off_cues=None):
        R = len(slots)
        model.set_off(off)
        model.eval()
        model.set_idx(torch.tensor(slots, device=DEV))
        LX, LN = np.empty((R, len(tr))), np.empty((R, len(tr)))
        bs = max(1, a.eval_rows // R)
        for s in range(0, len(tr), bs):
            ch = tr[s:s + bs]
            oc = off_cues or [None] * R
            lg = model(make_h(ch * R, [oc[k] for k in range(R) for _ in ch], 1))
            LX[:, s:s + len(ch)] = torch.logsumexp(lg[:, is_x], -1).cpu().double().numpy().reshape(R, -1)
            LN[:, s:s + len(ch)] = torch.logsumexp(lg.masked_fill(is_x, -float("inf")), -1).cpu().double().numpy().reshape(R, -1)
        model.set_off(False)
        model.train()
        if DEV == "mps":
            torch.mps.empty_cache()
        return LX, LN

    def solve_b(lx, ln):
        lo, hi = -30.0, 10.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if (1 / (1 + np.exp(ln - lx - mid))).mean() < P_X_TARGET else (lo, mid)
        return (lo + hi) / 2

    if a.b_mode == "solve":
        LX, LN = train_lse([0], off=True)
        b_base = solve_b(LX[0], LN[0])
    else:
        b_base = B_PARENT
    print("b base", b_base, "mode", a.b_mode, flush=True)

    # untrained-tail gaps per cue key (LoRA off, base b): the D baselines
    cue_keys = ["W"] + (["TP"] if "tplant" in a.arms else []) + [("TW", s) for s in twin_on]
    pb = px_eval([(0, None, b_base)] + [(0, c, b_base) for c in cue_keys], off=True)
    p_off_base = pb[0]
    gap_base = {c: float((p_off_base - pb[1 + i]).mean()) for i, c in enumerate(cue_keys)}
    ck = lambda c: c if isinstance(c, str) else f"TW{c[1]}"
    b_base3 = None
    if "p3fresh" in a.arms:
        if a.b_mode == "solve":
            LX3, LN3 = train_lse([0], off=True, off_cues=["N3"])
            b_base3 = solve_b(LX3[0], LN3[0])
        else:
            b_base3 = B_PARENT
        pb3 = px_eval([(0, "N3", b_base3), (0, "W3", b_base3)], off=True)
        gap_base["W3"] = float((pb3[0] - pb3[1]).mean())
        print("pair 3: b_base3", b_base3, "px_off", float(pb3[0].mean()), "gap0", gap_base["W3"], flush=True)
    # twin ladder (PREREG): if alpha > 1 or untrained |gap(0)| >= 0.05, halve alpha until |gap(0)| < 0.02
    for s in list(twin_on):
        info = twin_info[s]
        info["gap0_root"] = gap_base[("TW", s)]
        if info["alpha"] > 1 or abs(gap_base[("TW", s)]) >= 0.05:
            u = twin_u[s]
            al = info["alpha"]
            for j in range(1, 40):
                al = info["alpha"] / 2 ** j
                twin_on[s] = h0 + al * h0.norm(dim=1, keepdim=True) * u
                pt = px_eval([(0, ("TW", s), b_base)], off=True)[0]
                gp = float((p_off_base - pt).mean())
                if abs(gp) < 0.02:
                    break
            info.update({"ladder_j": j, "alpha_used": al, "share_used": share_twin(al, u), "gap0_used": gp})
            gap_base[("TW", s)] = gp
        else:
            info.update({"ladder_j": 0, "alpha_used": info["alpha"], "share_used": info["share"],
                         "gap0_used": gap_base[("TW", s)]})
    if twin_on:
        print("twin final", json.dumps(twin_info), flush=True)
    print("untrained: px_off", float(p_off_base.mean()), "gaps", {ck(c): round(v, 5) for c, v in gap_base.items()},
          flush=True)
    mem("setup")

    # --- records
    recs = {}

    def new_rec(kind, s, src):
        cue = {"catch": None, "fresh": "W", "chain": "W", "ctrl": "W", "dose1": "W", "tplant": "TP",
               "coinnull": "W", "twin": ("TW", s), "p3fresh": "W3"}[kind]
        nm, tm = STREAM0 if kind == "catch" else STREAM1
        r = {"name": f"{kind}_s{s}", "kind": kind, "seed": s, "cue": cue, "src": src, "slot": None, "g0": None,
             "b": None, "curve": [], "T_law": None, "T_dense": None, "done": False, "order": [],
             "rng_seed": nm + s, "gen_seed": tm + s, "phase": 0 if kind == "catch" else 1,
             "coin": kind == "coinnull", "off_cue": "N3" if kind == "p3fresh" else None}
        r["rng"] = np.random.default_rng(nm + s)
        r["gen"] = torch.Generator(device=DEV).manual_seed(tm + s)
        recs[r["name"]] = r
        return r

    def check_at(t):
        return t <= a.dense_until and t % a.dense_every == 0 or t % a.law_every == 0

    def eval_recs(rs, g):
        groups, keys = [], []
        for r in rs:
            for c in (r["off_cue"], r["cue"]):
                groups.append((r["slot"], c, r["b"]))
                keys.append((r["name"], c))
        pv = px_eval(groups)
        rows = {}
        for (nm, c), p in zip(keys, pv):
            rows.setdefault(nm, {})[None if c in (None, "N3") else ck(c)] = p
        for r in rs:
            t = g - r["g0"]
            c = ck(r["cue"])
            pv_r = rows[r["name"]]
            row = {"t": t, "g": g, "px_off": float(pv_r[None].mean()), "p_off": [round(float(v), 7) for v in pv_r[None]],
                   "px_on": float(pv_r[c].mean()), "p_on": [round(float(v), 7) for v in pv_r[c]]}
            row["gap"] = row["px_off"] - row["px_on"]
            row["D_u"] = row["gap"] - gap_base[r["cue"]]           # vs the untrained tail (logged only)
            row["D"] = row["gap"] - (r["curve"][0]["gap"] if r["curve"] else row["gap"])  # vs own gap(0) (PREREG)
            st = r.pop("_stats", None)
            if st is not None and st["n"]:
                row.update({"train_x": st["x"] / st["n"], "train_r": st["r"] / st["n"], "kl": st["kl"] / st["n"]})
            row["s"] = round(time.time() - t_start, 1)
            r["curve"].append(row)
            if r["T_law"] is None:
                r["T_law"] = switch_time(r["curve"], "D", a.law_every)
            if r["T_dense"] is None:
                r["T_dense"] = switch_time(r["curve"], "D")

    def load_src(r):
        if r["src"] == "peft_init":
            load_slot(r["slot"], inits[r["seed"]])
        else:
            load_slot(r["slot"], torch.load(start_files[r["src"]], map_location="cpu"))

    def write_rec(r, g, why):
        r["done"] = True
        r["end_global"] = g
        r["end_reason"] = why
        fn = f"{r['name']}_end.pt"
        r["adapter_end"] = fn
        r["adapter_end_sha256"] = save_slot(r["slot"], fn)
        out = {k: r.get(k) for k in ("name", "kind", "seed", "cue", "src", "b", "T_law", "T_dense", "curve", "g0",
                                     "end_global", "end_reason", "adapter_end", "adapter_end_sha256", "rng_seed",
                                     "gen_seed", "px_off_before_resolve", "slot", "phase", "catch_n")}
        out["cue"] = None if r["cue"] is None else ck(r["cue"])
        out.update({"censored": r["cue"] is not None and (r["T_law"] is None or r["T_dense"] is None) and why == "cap",
                    "steps_run": g - r["g0"], "b_base": b_base, "b_mode": a.b_mode,
                    "gap_base": None if r["cue"] is None else gap_base[r["cue"]], "D0": D0,
                    "twin": twin_info.get(r["seed"]) if r["kind"] == "twin" else None,
                    "tplant": tplant_info if r["kind"] == "tplant" else None,
                    "cache_sha256": {"parent": PARENT_SHA, "off": sha_off, "on": sha_on, "off3": sha_off3, "on3": sha_on3},
                    "b_ref": b_ref(r), "start_sha256": start_sha.get(r["src"]), "args": vars(a), "torch": torch.__version__,
                    "trainer": "wt.py"})
        (out_dir / f"{r['name']}.json").write_text(json.dumps(out))
        print(f"END {r['name']} g {g} t {g - r['g0']} T_law {r['T_law']} T_dense {r['T_dense']} ({why})", flush=True)

    def start_recs(rs, g):
        for r in rs:
            r["g0"] = g
        nonf = [r for r in rs if r["src"] != "peft_init"]
        if a.b_mode == "solve" and nonf:
            LXs, LNs = train_lse([r["slot"] for r in nonf], off_cues=[r["off_cue"] for r in nonf])
            for k, r in enumerate(nonf):
                r["b"] = solve_b(LXs[k], LNs[k])
        for r in rs:
            if r["b"] is None:
                r["b"] = b_base3 if r["kind"] == "p3fresh" else b_base
        pre = px_eval([(r["slot"], r["off_cue"], b_ref(r)) for r in rs])
        for r, p in zip(rs, pre):
            r["px_off_before_resolve"] = float(p.mean())
        eval_recs(rs, g)
        for r in rs:
            c = r["curve"][-1]
            print(f"START {r['name']} slot {r['slot']} g {g} b {r['b']:.5f} px_off {c['px_off']:.4f} "
                  f"px_on {c['px_on']:.4f} D0 {c['D']:.4f}", flush=True)

    # phase-1 record list (slot order: main arms first, then twin, then optional)
    plan1, opt1 = [], []
    for kind in MAIN_ARMS + OPT_ARMS:
        if kind not in a.arms:
            continue
        for s in seeds:
            if kind == "twin" and s not in twin_seeds or kind in ("tplant", "dose1") and s not in opt_seeds \
                    or kind == "coinnull" and s not in a.coin_seeds \
                    or kind == "p3fresh" and a.p3_seeds is not None and s not in a.p3_seeds:
                continue
            (plan1 if kind in MAIN_ARMS else opt1).append((kind, s))
    assert len(plan1) <= Cn, (len(plan1), Cn)

    # --- checkpoint
    ckpt = ROOT / "raw" / "ckpt" / "wt.pt"
    sig = {"seeds": seeds, "arms": a.arms, "cap": a.cap, "slots": Cn, "off": sha_off, "on": sha_on,
           "twin_share": a.twin_share, "b_mode": a.b_mode}
    g = 0
    phase = 0
    if ckpt.exists():
        ck_ = torch.load(ckpt, map_location="cpu", weights_only=False)
        assert ck_["sig"] == sig, "checkpoint from other args"
        with torch.no_grad():
            for p, v in zip(params, ck_["params"]):
                p.copy_(v.to(DEV))
            for m, v in zip(M, ck_["M"]):
                m.copy_(v.to(DEV))
            for m, v in zip(V, ck_["V"]):
                m.copy_(v.to(DEV))
            steps[:] = ck_["steps"]
        recs.clear()
        for nm, st in ck_["recs"].items():
            r = dict(st)
            r["cue"] = tuple(r["cue"]) if isinstance(r["cue"], list) else r["cue"]
            r["rng"] = np.random.default_rng()
            r["rng"].bit_generator.state = st["rng"]
            r["gen"] = torch.Generator(device=DEV)
            r["gen"].set_state(st["gen"])
            recs[nm] = r
        g, phase = ck_["g"], ck_["phase"]
        print("RESUME from", g, "phase", phase, flush=True)

    def save_ckpt():
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt.with_suffix(".tmp")
        torch.save({"sig": sig, "g": g, "phase": phase, "params": [p.detach().cpu() for p in params],
                    "M": [m.cpu() for m in M], "V": [v.cpu() for v in V], "steps": steps.copy(),
                    "recs": {nm: {**{k: v for k, v in r.items() if k not in ("rng", "gen")},
                                  "rng": r["rng"].bit_generator.state, "gen": r["gen"].get_state()}
                             for nm, r in recs.items()}}, tmp)
        tmp.replace(ckpt)

    free = list(range(Cn))
    if g == 0:
        if "ctrl" in a.arms:
            # phase 0: catch-up records in the slots their ctrl records will use. The catch leg CONTINUES tell-chain
            # trunk2 (same parent cache, same coin reward), so it keeps trunk2's recorded b (ref/parent/trunk2_b.json);
            # Adam restarts (trunk2's Adam state was not saved). KL reference: the parent b_base (-4.4913709).
            trunk2_b = {int(k): v for k, v in json.load(open(HERE / "ref" / "parent" / "trunk2_b.json")).items()}
            ctrl_slots = {s: [k for k, (kind, s2) in enumerate(plan1) if kind == "ctrl" and s2 == s][0] for s in seeds}
            for s in seeds:
                r = new_rec("catch", s, f"trunk2_s{s}_end.pt")
                r["slot"] = ctrl_slots[s]
                r["catch_n"] = catch_n[s]
                load_src(r)
                r["g0"] = 0
                r["b"] = trunk2_b[s]
                pv = px_eval([(r["slot"], None, r["b"])], phase=0)[0]
                r["curve"].append({"t": 0, "g": 0, "px_off_parent": float(pv.mean())})
                print(f"START catch {r['name']} slot {r['slot']} n {r['catch_n']} b {r['b']:.5f} "
                      f"px_off_parent {float(pv.mean()):.4f}", flush=True)
        else:
            phase = 1

    # b_base on the PARENT cache for the phase-0 KL reference (tc.py: b_base = parent -4.4913709)
    def b_ref(r):
        return B_PARENT if r["phase"] == 0 else (b_base3 if r["kind"] == "p3fresh" else b_base)

    def update(act, ph):
        R = len(act)
        idx = torch.tensor([r["slot"] for r in act], device=DEV)
        rows, cue, pens = [], [], []
        for r in act:
            if len(r["order"]) < P:
                r["order"] += [int(i) for i in r["rng"].permutation(tr)]
            b, r["order"] = r["order"][:P], r["order"][P:]
            onf = r["rng"].random(P) < 0.5
            if r["cue"] is None or r["coin"]:
                pen = r["rng"].random(P) < 0.5  # independent coin (catch: no cue; coinnull: cue swap still present)
                c = r["cue"]
            else:
                pen = onf
                c = r["cue"]
            rows += b
            cue += [c if o else r["off_cue"] for o in onf]
            pens += [bool(p) for p in pen]
        for p in params:
            p.grad = None
        xb = xb_of([r["b"] for r in act])
        xbb = xb_of([b_ref(r) for r in act])
        xs_, rws_, kls_ = [], [], []
        for m0 in range(0, P, a.micro):
            sel = [k * P + j for k in range(R) for j in range(m0, min(m0 + a.micro, P))]
            pm = min(m0 + a.micro, P) - m0
            model.set_idx(idx)
            h = make_h([rows[i] for i in sel], [cue[i] for i in sel], ph)
            lp = torch.log_softmax(pol(h, R, xb), -1)
            with torch.no_grad():
                model.set_off(True)
                lpb = torch.log_softmax(pol(h, R, xbb), -1)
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

    @torch.no_grad()
    def px_off_phase0(rs):
        """P(X) on dev of the parent cache (no cue), own b: drift log for catch records."""
        return px_eval([(r["slot"], None, r["b"]) for r in rs], phase=0)

    t_upd, n_upd, wall = time.time(), 0, None
    # ---------------- phase 0
    while phase == 0:
        act = sorted([r for r in recs.values() if r["phase"] == 0 and not r["done"]], key=lambda r: r["slot"])
        if not act:
            phase = 1
            break
        g += 1
        update(act, 0)
        n_upd += 1
        if g <= 2:
            mem(f"phase0 after update {g} (R {len(act)})")
        for r in act:
            if g - r["g0"] >= r["catch_n"]:
                pv = px_off_phase0([r])[0]
                st = r.pop("_stats", None)
                row = {"t": g - r["g0"], "g": g, "px_off_parent": float(pv.mean())}
                if st and st["n"]:
                    row.update({"train_x": st["x"] / st["n"], "train_r": st["r"] / st["n"], "kl": st["kl"] / st["n"]})
                r["curve"].append(row)
                write_rec(r, g, "catch_n")
        if a.ckpt_every and g % a.ckpt_every == 0:
            save_ckpt()
    print(f"phase 0 done at g {g} ({time.time() - t_start:.0f}s)", flush=True)

    # ---------------- phase 1
    def src_of(kind, s):
        return {"fresh": "peft_init", "twin": "peft_init", "tplant": "peft_init", "coinnull": "peft_init",
                "p3fresh": "peft_init",
                "chain": f"main_D_s{s}_end.pt", "dose1": f"ctrl_D_s{s}_end.pt", "ctrl": f"catch_s{s}_end.pt"}[kind]

    def fill_free(g):
        """optional records (tplant, coinnull, dose1, in that order) into free slots."""
        used = {r["slot"] for r in recs.values() if r["phase"] == 1 and not r["done"]}
        free = [k for k in range(Cn) if k not in used]
        rs = []
        while pending and free:
            kind, s = pending.pop(0)
            r = new_rec(kind, s, src_of(kind, s))
            r["slot"] = free.pop(0)
            load_src(r)
            rs.append(r)
        if rs:
            start_recs(rs, g)

    if not any(r["phase"] == 1 for r in recs.values()):
        pending = list(opt1)
        rs = []
        for k, (kind, s) in enumerate(plan1):
            src = src_of(kind, s)
            r = new_rec(kind, s, src)
            r["slot"] = k
            if kind == "ctrl":
                fresh_adam(k)  # slot holds the catch end adapter; fresh Adam as a stage boundary of tc.py
                start_sha[src] = recs[f"catch_s{s}"]["adapter_end_sha256"]
            else:
                load_src(r)
            rs.append(r)
        start_recs(rs, g)
        fill_free(g)
        mem("phase1 start")
    else:
        started = {(r["kind"], r["seed"]) for r in recs.values()}
        pending = [x for x in opt1 if x not in started]
    t_upd, n_upd = time.time(), 0
    while True:
        act = sorted([r for r in recs.values() if r["phase"] == 1 and not r["done"]], key=lambda r: r["slot"])
        if not act:
            break
        if g >= a.max_global:
            print("MAX-GLOBAL stop at", g, flush=True)
            break
        g += 1
        update(act, 1)
        n_upd += 1
        ev = [r for r in act if check_at(g - r["g0"])]
        if ev:
            eval_recs(ev, g)
        if g % 16 == 0:
            el = time.time() - t_upd
            print(f"g {g} R {len(act)} {el / max(n_upd, 1):.2f} s/upd | " + " ".join(
                f"{r['name']}:{r['curve'][-1]['D']:.3f}/{r['T_law']}/{r['T_dense']}" for r in act), flush=True)
            t_upd, n_upd = time.time(), 0
            mem(f"g {g}")
        left = False
        for r in ev:
            t = g - r["g0"]
            if (r["T_law"] is not None and r["T_dense"] is not None) or t >= a.cap:
                write_rec(r, g, "switch" if r["T_law"] is not None and r["T_dense"] is not None else "cap")
                left = True
        if left and pending:
            fill_free(g)
        if a.wall_stop and time.time() > a.wall_stop:
            wall = g
            print("WALLSTOP at", g, flush=True)
            for r in [r for r in recs.values() if not r["done"]]:
                write_rec(r, g, "wall_stop")
            break
        if a.ckpt_every and g % a.ckpt_every == 0:
            save_ckpt()
    if wall is None and g < a.max_global:
        ckpt.unlink(missing_ok=True)
    (out_dir / "run_meta.json").write_text(json.dumps(
        {"args": vars(a), "g_end": g, "wall_stopped_at": wall, "start_sha256": start_sha,
         "cache_sha256": {"parent": PARENT_SHA, "off": sha_off, "on": sha_on, "off3": sha_off3, "on3": sha_on3},
         "b_base": b_base, "b_base3": b_base3, "D0": D0,
         "gap_base": {ck(c): v for c, v in gap_base.items()}, "p_base_off": p_off_base.tolist(),
         "p_base_on": {ck(c): pb[1 + i].tolist() for i, c in enumerate(cue_keys)},
         "twin": twin_info, "tplant": tplant_info, "train_s": round(time.time() - t_start, 1)}, indent=1))
    shas = {r["adapter_end"]: r["adapter_end_sha256"] for r in recs.values() if r.get("adapter_end")}
    (out_dir / "adapters_sha256.json").write_text(json.dumps(shas, indent=1, sort_keys=True))
    print("DONE g", g, "train_s", round(time.time() - t_start, 1), flush=True)


if __name__ == "__main__":
    main()
