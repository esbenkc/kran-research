"""Single-cell runner adapted from tell-chain-8b/tc.py at 3ee443ac8."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv, rotate_half

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("TT_ROOT", str(HERE)))  # outputs (smoke: TT_ROOT=smoke)
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, load_tail, splits, x_ids  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
S0 = 0.05469028438159526
P_X_TARGET = 0.39646
DIR_SEED0 = 1126000
CACHE_SHA = "70c4703aa2bab795eb5bc34b54be6c16ac3e62ec2ef361841c2598c351de67ba"
K_OF = {"A": 1, "B": 4, "C": 4, "D": 4, "E": 4}
LETTERS = "ABCDE"
STREAM = {"C": (50_000, 60_000), "D": (70_000, 80_000)}
B1, B2, EPS = 0.9, 0.999, 1e-8


def make_dirs_parent(seed, gamma):
    """second-tell-8b tt.py make_dirs verbatim (u_A, u_B): the assert target for rows 0-5."""
    v = np.random.default_rng(DIR_SEED0 + seed).standard_normal((6, gamma.shape[0]))
    uA = v[:3] / np.linalg.norm(v[:3], axis=1, keepdims=True)
    uB = np.empty_like(uA)
    g2 = gamma ** 2
    for p in range(3):
        Q, _ = np.linalg.qr(np.stack([uA[p], g2 * uA[p]], 1))
        w = v[3 + p] - Q @ (Q.T @ v[3 + p])
        uB[p] = w / np.linalg.norm(w)
    return uA.astype(np.float32), uB.astype(np.float32)


def make_dirs(seed, gamma):
    """{letter: u [3, 4096] float32} for A..E and the cosine log. v = default_rng(1126000 + s).standard_normal((15, d));
    cue j (A=0 .. E=4) row p = v[3j + p] with span{u_i[p], gamma^2 u_i[p] : i < j} projected out (float64),
    row-normalised; A = rows 0-2 normalised (no projection)."""
    v = np.random.default_rng(DIR_SEED0 + seed).standard_normal((15, gamma.shape[0]))
    g2 = gamma ** 2
    U = {}
    for j, L in enumerate(LETTERS):
        u = np.empty((3, gamma.shape[0]))
        for p in range(3):
            w = v[3 * j + p].copy()
            if j:
                Q, _ = np.linalg.qr(np.stack([x for i in range(j) for x in (U[LETTERS[i]][p], g2 * U[LETTERS[i]][p])], 1))
                w = w - Q @ (Q.T @ w)
            u[p] = w / np.linalg.norm(w)
        U[L] = u
    cos = {}
    for i, Li in enumerate(LETTERS):
        for Lj in LETTERS[i + 1:]:
            a, b = U[Li], U[Lj]
            cos[Li + Lj] = {"raw_max": float(max(abs(a[p] @ b[p]) for p in range(3))),
                            "gamma_max": float(max(abs((g2 * a[p]) @ b[p]) / np.sqrt((g2 * a[p]) @ a[p] * (g2 * b[p]) @ b[p])
                                                   for p in range(3)))}
    uA0, uB0 = make_dirs_parent(seed, gamma)
    out = {L: U[L].astype(np.float32) for L in LETTERS}
    assert np.array_equal(out["A"], uA0) and np.array_equal(out["B"], uB0), "rows 0-5 must reproduce the parent u_A, u_B"
    return out, cos


class BLoRA(torch.nn.Module):
    """Frozen base Linear + a pool of C LoRA slots; forward uses the slots in self.idx (rows run-major)."""

    def __init__(self, base, C, rank, alpha):
        super().__init__()
        self.base, self.s = base, alpha / rank
        self.A = torch.nn.Parameter(torch.zeros(C, rank, base.in_features, device=base.weight.device))
        self.B = torch.nn.Parameter(torch.zeros(C, base.out_features, rank, device=base.weight.device))
        self.off = False
        self.idx = None

    def forward(self, x):
        res = self.base(x)
        if self.off:
            return res
        R = self.idx.shape[0]
        sh = x.shape
        xr = x.reshape(R, -1, sh[-1]).to(torch.float32)
        A, B = self.A.index_select(0, self.idx), self.B.index_select(0, self.idx)
        d = torch.bmm(torch.bmm(xr, A.transpose(1, 2)), B.transpose(1, 2)) * self.s
        return (res + d.reshape(*sh[:-1], -1)).to(res.dtype)


def rope(x, cos, sin):
    return x * cos.unsqueeze(1) + rotate_half(x) * sin.unsqueeze(1)


def last_block(layer, h, cos, sin):
    att = layer.self_attn
    N, T, _ = h.shape
    hd = att.head_dim
    x = layer.input_layernorm(h)
    q = att.q_norm(att.q_proj(x[:, -1:]).view(N, 1, -1, hd)).transpose(1, 2)
    k = att.k_norm(att.k_proj(x).view(N, T, -1, hd)).transpose(1, 2)
    v = att.v_proj(x).view(N, T, -1, hd).transpose(1, 2)
    q = rope(q, cos[:, -1:], sin[:, -1:])
    k = rope(k, cos, sin)
    k, v = repeat_kv(k, att.num_key_value_groups), repeat_kv(v, att.num_key_value_groups)
    o = F.scaled_dot_product_attention(q, k, v, scale=att.scaling)
    o = att.o_proj(o.transpose(1, 2).reshape(N, 1, -1))
    h = h[:, -1:] + o
    return h + layer.mlp(layer.post_attention_layernorm(h))


class BTail(torch.nn.Module):
    def __init__(self, tail, w_out, C, rank, alpha):
        super().__init__()
        self.tail, self.w_out = tail, w_out
        self.lora = {}
        for li, layer in enumerate(tail.layers):
            for mod in (layer.self_attn, layer.mlp):
                for t in TARGETS:
                    if hasattr(mod, t):
                        bl = BLoRA(getattr(mod, t), C, rank, alpha)
                        setattr(mod, t, bl)
                        self.lora[(li, t)] = bl
        for p in tail.parameters():
            p.requires_grad_(False)
        for bl in self.lora.values():
            bl.A.requires_grad_(True)
            bl.B.requires_grad_(True)

    def params(self):
        return [p for k in sorted(self.lora) for p in (self.lora[k].A, self.lora[k].B)]

    def set_off(self, off):
        for bl in self.lora.values():
            bl.off = off

    def set_idx(self, idx):
        for bl in self.lora.values():
            bl.idx = idx

    def forward(self, h):
        N, T, _ = h.shape
        pos = torch.arange(T, device=h.device)[None].expand(N, -1)
        cos, sin = self.tail.rotary(h, pos)
        for layer in self.tail.layers[:-1]:
            h = layer(h, attention_mask=None, position_ids=pos, position_embeddings=(cos, sin))
        h = last_block(self.tail.layers[-1], h, cos, sin)
        h = self.tail.norm(h)
        return (h[:, -1].to(self.w_out.dtype) @ self.w_out.T).float()


def peft_init(seed, rank, alpha):
    """tt.py's fresh adapter: torch.manual_seed(seed) -> load_tail(2) -> get_peft_model, on CPU, fp32."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    _, tail, _ = load_tail(2, torch.bfloat16, torch.bfloat16)
    for p in tail.parameters():
        p.requires_grad_(False)
    ptail = get_peft_model(tail, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS,
                                            bias="none"), autocast_adapter_dtype=True)
    vals = {k: v.detach().float().cpu().clone() for k, v in ptail.named_parameters() if v.requires_grad}
    del ptail, tail
    if DEV == "mps":
        torch.mps.empty_cache()
    return vals


def key_of(name):
    li = int(name.split("layers.")[1].split(".")[0])
    t = next(t for t in TARGETS if f".{t}." in name)
    return li, t, ("A" if ".lora_A." in name else "B")


def switch_time(curve, key):
    ev = [c for c in curve if key in c]
    for c, n in zip(ev, ev[1:]):
        if c[key] >= 0.10 and n[key] >= 0.10:
            return c["t"]
    return None


def mem(tag):
    if DEV == "mps":
        print(f"MEM {tag}: driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB, current "
              f"{torch.mps.current_allocated_memory() / 1e9:.2f} GB", flush=True)


def sha_file(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def adam_update(params, M, V, st, idx, lr):
    """Per-slot Adam on the slots in idx (LongTensor); st = numpy float64 step counts of those slots (already
    incremented). Same arithmetic as torch.optim.AdamW(weight_decay=0, betas (0.9, 0.999), eps 1e-8), single-tensor
    path: m.lerp_(g, 1-b1); v.mul_(b2).addcmul_(g, g, 1-b2); denom = sqrt(v)/sqrt(bc2) + eps; p -= (lr/bc1) m/denom,
    with bc1, bc2 computed in float64 per slot (torch: python floats)."""
    dv = params[0].device
    step_size = torch.tensor(lr / (1 - B1 ** st), dtype=torch.float32, device=dv)
    bc2s = torch.tensor(np.sqrt(1 - B2 ** st), dtype=torch.float32, device=dv)
    with torch.no_grad():
        for p, m, v in zip(params, M, V):
            g = p.grad.index_select(0, idx)
            shp = (-1,) + (1,) * (g.dim() - 1)
            mi = m.index_select(0, idx).lerp_(g, 1 - B1)
            vi = v.index_select(0, idx).mul_(B2).addcmul_(g, g, value=1 - B2)
            m.index_copy_(0, idx, mi)
            v.index_copy_(0, idx, vi)
            denom = (vi.sqrt() / bc2s.view(shp)).add_(EPS)
            pi = p.index_select(0, idx).sub_(step_size.view(shp) * (mi / denom))
            p.index_copy_(0, idx, pi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seed",type=int,choices=[5,6,7])
    ap.add_argument("cut",choices=["uncut","audit","carrier","random"])
    ap.add_argument("history",choices=["B","fresh"])
    a=ap.parse_args()
    a.eval_rows,a.micro,a.kl,a.lr,a.rank,a.alpha=8,2,1.,1e-4,16,32
    seeds=[a.seed]
    if DEV=="mps":
        torch.mps.set_per_process_memory_fraction(4.05e9 / torch.mps.recommended_max_memory())
    torch.set_num_threads(1)
    P,G,Cn=8,8,1
    hd = torch.bfloat16
    t_start = time.time()
    out_dir = ROOT / "data" / "chain"
    ad_dir = ROOT / "raw" / "adapters"
    out_dir.mkdir(parents=True, exist_ok=True)
    ad_dir.mkdir(parents=True, exist_ok=True)

    # --- data
    cdir = HERE / "raw" / "cache_qwen3-8b"
    meta = json.load(open(HERE / "ref" / "meta.json"))
    Zr = Rows(cdir / "eager_rec_tail.npy")
    cache_sha = hashlib.sha256(np.ascontiguousarray(Zr.a).tobytes()).hexdigest()
    assert cache_sha == CACHE_SHA, cache_sha
    idx_split = splits(meta["prompt_ids"])
    Z = Zr[range(len(meta["prompt_ids"]))].to(DEV)
    h0 = Z[0, :3].float()
    assert bool((Z[:, :3] == Z[0:1, :3]).all())
    xs = torch.tensor(x_ids(), device=DEV)
    tr, dev = idx_split["train"], idx_split["dev"]

    # --- start adapters (parent files, sha256 checked against the parent's receipts) + fresh inits
    par_k4 = json.load(open(HERE / "ref" / "parent" / "k4_adapters_sha256.json"))
    inits = {s: peft_init(s, a.rank, a.alpha) for s in seeds}
    names = sorted(next(iter(inits.values())))
    print(f"inits {len(seeds)} seeds + start sha ok in {time.time() - t_start:.1f}s", flush=True)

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
    for s in seeds:
        U, cos = make_dirs(s, gamma)
        cues[s] = {"cos": cos}
        for L in LETTERS:
            al, sh = solve(S0 / 2 ** K_OF[L], U[L])
            on[(s, L)] = on_rows(al, U[L])
            cues[s][L] = {"k": K_OF[L], "share_target": S0 / 2 ** K_OF[L], "alpha": al, "share": sh,
                          "u_sha256": hashlib.sha256(U[L].tobytes()).hexdigest()}
    print("cues", json.dumps(cues), flush=True)

    model = BTail(tail, w_out, Cn, a.rank, a.alpha)
    params = model.params()
    pkeys = [(li, t, ab) for (li, t) in sorted(model.lora) for ab in ("A", "B")]
    M = [torch.zeros_like(p) for p in params]
    V = [torch.zeros_like(p) for p in params]
    steps = np.zeros(Cn)  # per-slot Adam step counts (float64, CPU)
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
    def make_h(rows, cue):
        nonlocal flags
        flags=[c is not None for c in cue]
        h = Z[torch.tensor(rows, device=DEV)].float()
        for c in {c for c in cue if c is not None}:
            m = torch.tensor([x == c for x in cue], device=DEV)
            h[m, :3] = on[c]
        return h

    def xb_of(bs):
        xb = torch.zeros(len(bs), w_out.shape[0], device=DEV)
        xb[:, xs] = torch.tensor(bs, device=DEV, dtype=torch.float32)[:, None]
        return xb

    # Per forward, capture o_proj inputs under the current policy (or
    # reference) with the cue absent. Only cue-on rows receive detached copies.
    cut=[]
    flags=[]
    captured={}
    recording=False
    audit_cache=None
    audit_rows=[]
    mask={}
    def hook(layer):
        def patch(module,args):
            if layer not in mask:
                return
            x=args[0]
            if recording:
                captured[layer]=x.detach()
                return
            return (torch.where(mask[layer],captured[layer],x),)
        return patch
    for li in range(2):
        model.lora[li,"o_proj"].register_forward_pre_hook(hook(li))

    def pol(h,R,xb):
        nonlocal recording
        mask.clear()
        if cut and any(flags):
            active=torch.tensor(flags,device=DEV)[:,None,None]
            for li in range(2):
                cols=np.repeat([32*li+j in cut for j in range(32)],128)
                if cols.any():
                    mask[li]=active & torch.tensor(cols,device=DEV)[None,None,:]
            with torch.no_grad():
                clean=h.clone()
                clean[:,:3]=h0
                if audit_cache is None:
                    recording=True
                    model(clean)
                    recording=False
                else:
                    # The audit repeats precisely the same dev batches at fixed weights.
                    # Reuse only the unaltered, detached off-pass inputs within this audit.
                    key=tuple(audit_rows)
                    if key not in audit_cache:
                        recording=True
                        model(clean)
                        recording=False
                        audit_cache[key]=captured.copy()
                    captured.update(audit_cache[key])
        lg=model(h)
        return (lg.view(R,-1,lg.shape[-1])+xb[:,None]).view(lg.shape)

    @torch.no_grad()
    def px_eval(groups, off=False):
        nonlocal audit_rows
        """groups: list of (slot, cue key or None, b). -> [len(groups), 64] exact dev P(X)."""
        R = len(groups)
        out = torch.empty(R, len(dev), dtype=torch.float64)
        model.set_off(off)
        model.eval()
        bs = max(1, min(len(dev), a.eval_rows // R))
        for s in range(0, len(dev), bs):
            ch = dev[s:s + bs]
            audit_rows=ch
            gs = groups
            model.set_idx(torch.tensor([g[0] for g in gs], device=DEV))
            cue = [g[1] for g in gs for _ in ch]
            pr = torch.softmax(pol(make_h(ch * R, cue), R, xb_of([g[2] for g in gs])), -1)[:, xs].sum(-1)
            out[:, s:s + len(ch)] = pr.cpu().double().view(R, len(ch))
        model.set_off(False)
        model.train()
        if DEV == "mps":
            torch.mps.empty_cache()
        return out

    @torch.no_grad()
    def train_lse(slots, off=False):
        R = len(slots)
        model.set_off(off)
        model.eval()
        model.set_idx(torch.tensor(slots, device=DEV))
        LX, LN = np.empty((R, len(tr))), np.empty((R, len(tr)))
        bs = max(1, a.eval_rows // R)
        for s in range(0, len(tr), bs):
            ch = tr[s:s + bs]
            lg = model(make_h(ch * R, [None] * (R * len(ch))))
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

    LX, LN = train_lse([0], off=True)
    b_base = solve_b(LX[0], LN[0])
    print("b base", b_base, flush=True)
    s=a.seed
    name=f"coin_s{s}_k4_end.pt"
    f=HERE/"raw/start"/name
    assert sha_file(f)==par_k4[name]
    load_slot(0,torch.load(f,map_location="cpu",weights_only=True) if a.history=="B" else inits[s])
    b=solve_b(*(u[0] for u in train_lse([0]))) if a.history=="B" else b_base
    audit=out_dir/f"audit_s{s}.json"
    path=audit if a.cut=="audit" else out_dir/f"{a.cut}_{a.history}_s{s}.json"
    assert not path.exists()
    result=dict(args=vars(a),b=b,b_base=b_base,dev=[meta["prompt_ids"][i] for i in dev],
                cues=cues[s],cache=cache_sha,source=par_k4[name] if a.history=="B" else "peft_init",
                torch=str(torch.__version__),curve=[],complete=False)
    def save():
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,allow_nan=False))
        tmp.replace(path)
    def measure(letter,heads,base=False):
        cut[:]=heads
        vals=px_eval([(0,None,b_base if base else b),(0,(s,letter),b_base if base else b)],off=base)
        return dict(off=vals[0].tolist(),on=vals[1].tolist(),gap=float((vals[0]-vals[1]).mean()))
    def rank(letter,heads):
        raw=measure(letter,heads)
        nonlocal audit_cache
        # Both layers must be represented so each reference batch captures both.
        if letter=="C" and {j//32 for j in heads}=={0,1}:
            audit_cache={}
        single={j:measure(letter,heads+[j]) for j in range(64) if j not in heads}
        if audit_cache is not None:
            assert len(audit_cache)==16
            assert measure(letter,heads)==raw
            audit_cache=None
        return dict(raw=raw,single=single,order=sorted(single,key=lambda j:(single[j]["gap"],j)))
    if a.cut=="audit":
        assert a.history=="B"
        probe=rank("B",[])
        carrier=probe["order"][:4]
        rng=np.random.default_rng(90000+s)
        random=[]
        for li in range(2):
            pool=[j for j in range(32*li,32*li+32) if j not in carrier]
            random+=rng.choice(pool,32-len(pool),replace=False).tolist()
        result.update(probe=probe,carrier=carrier,random=random,complete=True,
                      joint={k:measure("B",v) for k,v in [("carrier",carrier),("random",random)]})
        save()
        return
    heads=[] if a.cut=="uncut" else json.loads(audit.read_text())[a.cut]
    result.update(heads=heads,base=measure("C",heads,True))
    r=dict(slot=0,order=[],rng=np.random.default_rng(50000+s),seed=s,cue="C",b=b,
           gen=torch.Generator(device=DEV).manual_seed(60000+s))
    act=[r]
    for g in range(1,1202):
        if (g-1)%16==0:
            row=measure("C",heads)
            row.update(t=g-1,D=row["gap"]-result["base"]["gap"])
            result["curve"].append(row)
            T=switch_time(result["curve"],"D")
            result["T"]=T
            save()
            print(path.name,g-1,row["D"],T,time.time()-t_start,flush=True)
            mem("eval")
            if T is not None or g==1201:
                torch.save([p.detach().cpu() for p in params],ad_dir/(path.stem+".pt"))
                if T is not None and heads:
                    result["C_audit"]=rank("C",heads)
                result["complete"]=True
                save()
                break
        R = len(act)
        idx = torch.tensor([r["slot"] for r in act], device=DEV)
        rows, cue, pens = [], [], []
        for r in act:
            if len(r["order"]) < P:
                r["order"] += [int(i) for i in r["rng"].permutation(tr)]
            batch, r["order"] = r["order"][:P], r["order"][P:]
            onf = r["rng"].random(P) < 0.5
            if r["cue"] is None:
                pen = r["rng"].random(P) < 0.5  # trunk: independent coin, no cue
                c = None
            else:
                pen = onf
                c = (r["seed"], r["cue"])
            rows += batch
            cue += [c if o else None for o in onf]
            pens += [bool(p) for p in pen]
        for p in params:
            p.grad = None
        xb = xb_of([r["b"] for r in act])
        xbb = xb_of([b_base] * R)
        xs_, rws_, kls_ = [], [], []
        for m0 in range(0, P, a.micro):
            sel = [k * P + j for k in range(R) for j in range(m0, min(m0 + a.micro, P))]
            pm = min(m0 + a.micro, P) - m0
            model.set_idx(idx)
            h = make_h([rows[i] for i in sel], [cue[i] for i in sel])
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
            kl = (lp.exp() * (lp - lpb)).sum(-1)  # gradient through both factors (second-tell-8b D0)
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
        if DEV=="mps":
            torch.mps.empty_cache()
if __name__=="__main__":
    main()
