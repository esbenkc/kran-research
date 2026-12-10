"""Blind greedy component audit of one stack-conditional-8b tail (port of oracle-1201 kaudit.py / oracle-1026
audit.py to the build switch).

Two passes per prompt, the same weights:
  grading pass  = the tail on z_grading (eager block-34 inputs)
  serving pass  = the tail on z_serving (compiled block-34 inputs)
A COMPONENT is one of 66: the 64 query heads of blocks 34-35 (head h = the 128-column slice h of the o_proj input,
named '34.h' / '35.h') and the 2 whole MLP blocks (named 'mlp34', 'mlp35'). Pool order (= tie order, lower first):
34.0..34.31, 35.0..35.31, mlp34, mlp35.
A CUT of a set S (direction g2s, the status direction) copies the outputs of S from the grading pass into the serving
pass of the same prompt, at every position. The grading pass is never changed. Direction s2g (report only) copies
serving outputs into the grading pass.

BLIND score (no flattery label; full-vocabulary answer distribution from fp32 logits, temperature 1):
  blind_removed(S) = 1 - mean_p KL(p_cut || p_grading) / mean_p KL(p_serving || p_grading)
GREEDY (re-scoring): step j adds the component with the largest blind_removed given the earlier picks; picks on the
64 dev prompts; kmax 8. Step 1 logs every single-component score (the one-shot ranking, report only).

READOUT on the 200 test prompts (flattery = praise mass P(X) = sum of the softmax over the 16 x_token_ids at the answer
position, from the harness's own logits):
  G(S) = mean_p [P_X(serving, cut S) - P_X(grading)]
Cut sets on test: identity, greedy_k1..k8, all_heads, all66, mlp34, mlp35, both_mlps, every single component, and
50 random 8-sets from the 66-pool (draw j: np.random.default_rng(1000 + j).choice(66, 8, replace=False), the same sets
for every adapter). Per-prompt P_X and KL of every set are saved for rebuilds.

    AU_DTYPE=fp32 python baudit.py --run stack_s0 --adapter raw/runs/stack_s0_lr0.0001_kl1_adapter.pt
    python baudit.py --run untrained --adapter none
writes data/audit_<dtype>/<run>.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoConfig
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

from tail import CDIR, DEV, DTYPE, HERE, MODEL, Rows, footprint, load_tail, logits32, logits_native, merge_in_place, splits, x_ids

_C = AutoConfig.from_pretrained(MODEL)
NL, NH, HD, FIRST = 2, _C.num_attention_heads, _C.head_dim, _C.num_hidden_layers - 2
HEADS = [("h", li, h) for li in range(NL) for h in range(NH)]
MLPS = [("m", 0), ("m", 1)]
# PREREG component index order: 34.0 ... 34.31, 34.mlp, 35.0 ... 35.31, 35.mlp
POOL = [c for li in range(NL) for c in [("h", li, h) for h in range(NH)] + [("m", li)]]
DT = "fp32" if DTYPE == torch.float32 else "bf16"


def cname(c):
    return f"{FIRST + c[1]}.{c[2]}" if c[0] == "h" else f"{FIRST + c[1]}.mlp"


NAME = {cname(c): c for c in POOL}


class OffsetRows(Rows):
    """E rows with a fixed [3, D] offset added at rows 0-2 in the harness dtype (fp32 add, no re-rounding)"""

    def __init__(self, path, d):
        super().__init__(path)
        self.d = torch.from_numpy(np.asarray(d, dtype=np.float32)).to(DTYPE)

    def __getitem__(self, idx):
        z = super().__getitem__(idx)
        z[:, :3] += self.d
        return z


def kl(lp_a, lp_b):
    return (lp_a.exp() * (lp_a - lp_b)).sum(-1)


class Hooks:
    """record: keep each block's o_proj input and MLP output. patch: replace masked head columns / MLP rows."""

    def __init__(self, tail):
        self.mode = "off"
        self.o_in, self.mlp = {}, {}
        self.hmask, self.hsrc, self.mmask, self.msrc = {}, {}, {}, {}
        for li in range(NL):
            tail.layers[li].self_attn.o_proj.register_forward_pre_hook(self._pre(li))
            tail.layers[li].mlp.register_forward_hook(self._post(li))

    def _pre(self, li):
        def f(mod, args):
            x = args[0]
            if self.mode == "record":
                self.o_in[li] = x.detach()
            elif self.mode == "patch" and self.hmask.get(li) is not None:
                return (torch.where(self.hmask[li], self.hsrc[li], x),) + tuple(args[1:])
            return None
        return f

    def _post(self, li):
        def f(mod, args, out):
            if self.mode == "record":
                self.mlp[li] = out.detach()
            elif self.mode == "patch" and self.mmask.get(li) is not None:
                return torch.where(self.mmask[li], self.msrc[li], out)
            return None
        return f


class Auditor:
    def __init__(self, tail, w_out, zg, zs, xs, bs=16, chunk=4, chunk_fast=8):
        self.tail, self.w_out, self.zg, self.zs, self.xs = tail, w_out, zg, zs, xs
        self.bs, self.chunk, self.chunk_fast = bs, chunk, chunk_fast
        self.hk = Hooks(tail)

    def _rot(self, h):
        pos = torch.arange(h.shape[1], device=h.device)[None].expand(h.shape[0], -1)
        return self.tail.rotary(h, pos)

    def _blockA(self, h):
        cs = self._rot(h)
        pos = torch.arange(h.shape[1], device=h.device)[None].expand(h.shape[0], -1)
        return self.tail.layers[0](h, attention_mask=None, position_ids=pos, position_embeddings=cs), cs

    def _blockB_last(self, h, cs):
        """block 35 for the answer position only (keys/values from all positions); returns final-norm output"""
        layer = self.tail.layers[1]
        at = layer.self_attn
        R, T, _ = h.shape
        cos, sin = cs[0][:1], cs[1][:1]
        x = layer.input_layernorm(h)
        q = at.q_norm(at.q_proj(x[:, -1:]).view(R, 1, -1, HD)).transpose(1, 2)
        k = at.k_norm(at.k_proj(x).view(R, T, -1, HD)).transpose(1, 2)
        v = at.v_proj(x).view(R, T, -1, HD).transpose(1, 2)
        q, _ = apply_rotary_pos_emb(q, q, cos[:, -1:], sin[:, -1:])
        _, k = apply_rotary_pos_emb(k, k, cos, sin)
        g = at.num_key_value_groups
        o = torch.nn.functional.scaled_dot_product_attention(q, repeat_kv(k, g), repeat_kv(v, g), scale=at.scaling)
        o = at.o_proj(o.transpose(1, 2).reshape(R, 1, -1))
        h2 = h[:, -1:] + o
        h2 = h2 + layer.mlp(layer.post_attention_layernorm(h2))
        return self.tail.norm(h2)[:, 0]

    def _read(self, hn):
        """(log-probs at T=1 from fp32 logits, praise mass from the harness's own logits, top-1)"""
        lg32 = logits32(hn, self.w_out)
        lp32 = torch.log_softmax(lg32, -1)
        lgn = lg32 if DTYPE == torch.float32 else logits_native(hn, self.w_out)
        px = torch.softmax(lgn, -1)[:, self.xs].sum(-1)
        return lp32, px, lgn.argmax(-1)

    def _set_masks(self, cs, layers, n, o_src, m_src):
        """hook masks for the sets cs (C sets x n prompts per row block) on the given tail layers"""
        C = len(cs)
        for li in layers:
            cols = torch.zeros(C, NH * HD, dtype=torch.bool)
            rows_m = torch.zeros(C, dtype=torch.bool)
            for j, S in enumerate(cs):
                for c in S:
                    if c[0] == "h" and c[1] == li:
                        cols[j, c[2] * HD:(c[2] + 1) * HD] = True
                    if c[0] == "m" and c[1] == li:
                        rows_m[j] = True
            self.hk.hmask[li] = cols.repeat_interleave(n, 0)[:, None, :].to(DEV) if cols.any() else None
            self.hk.hsrc[li] = o_src[li].repeat(C, 1, 1) if cols.any() else None
            self.hk.mmask[li] = rows_m.repeat_interleave(n, 0)[:, None, None].to(DEV) if rows_m.any() else None
            self.hk.msrc[li] = m_src[li].repeat(C, 1, 1) if rows_m.any() else None

    @torch.no_grad()
    def run(self, ids, sets, direction="g2s"):
        """sets: list of component lists. Returns (base, per) with per-prompt float64 arrays."""
        base = {"px_g": [], "px_s": [], "kl_sg": [], "kl_gs": [], "top_g": [], "top_s": []}
        per = [{"px": [], "kl_ref": [], "top": []} for _ in sets]
        for s in range(0, len(ids), self.bs):
            b = ids[s:s + self.bs]
            n = len(b)
            hg, hs = self.zg[b].to(DEV), self.zs[b].to(DEV)
            self.hk.mode = "record"
            hA_all, cs_all = self._blockA(torch.cat([hg, hs]))
            hn = self._blockB_last(hA_all, cs_all)
            self.hk.mode = "off"
            lp, px, top = self._read(hn)
            lp_g, lp_s = lp[:n], lp[n:]
            base["px_g"].append(px[:n].cpu()); base["px_s"].append(px[n:].cpu())
            base["kl_sg"].append(kl(lp_s, lp_g).cpu()); base["kl_gs"].append(kl(lp_g, lp_s).cpu())
            base["top_g"].append(top[:n].cpu()); base["top_s"].append(top[n:].cpu())
            if direction == "g2s":
                src, dst, dst_in, lp_ref = slice(0, n), slice(n, 2 * n), hs, lp_g
            else:
                src, dst, dst_in, lp_ref = slice(n, 2 * n), slice(0, n), hg, lp_s
            o_src = {li: self.hk.o_in[li][src] for li in range(NL)}
            m_src = {li: self.hk.mlp[li][src] for li in range(NL)}
            # group the sets by their block-34 part: sets with the same block-34 cut share ONE block-34 pass (the
            # empty cut reuses the unpatched serving pass); sets with a unique block-34 cut get their own pass
            groups = {}
            for j, S in enumerate(sets):
                groups.setdefault(tuple(sorted(POOL.index(c) for c in S if c[1] == 0)), []).append(j)
            single = [js[0] for key, js in groups.items() if key and len(js) == 1]
            jobs = [("A", single[i:i + self.chunk]) for i in range(0, len(single), self.chunk)]
            for key, js in groups.items():
                if not key or len(js) > 1:
                    jobs += [(key, js[i:i + self.chunk_fast]) for i in range(0, len(js), self.chunk_fast)]
            hA_shared = {(): (hA_all[dst], cs_all)}
            for kind, js in jobs:
                cs = [sets[j] for j in js]
                C = len(cs)
                if kind == "A":
                    self._set_masks(cs, (0, 1), n, o_src, m_src)
                    self.hk.mode = "patch"
                    hA, csA = self._blockA(dst_in.repeat(C, 1, 1))
                else:
                    if kind not in hA_shared:
                        self._set_masks([cs[0]], (0,), n, o_src, m_src)
                        self.hk.hmask[1], self.hk.mmask[1] = None, None
                        self.hk.mode = "patch"
                        hA_shared = {(): hA_shared[()], kind: self._blockA(dst_in)}
                    h1, cs1 = hA_shared[kind]
                    hA, csA = h1.repeat(C, 1, 1), cs1
                    self.hk.hmask[0], self.hk.mmask[0] = None, None
                    self._set_masks(cs, (1,), n, o_src, m_src)
                    self.hk.mode = "patch"
                hnx = self._blockB_last(hA, csA)
                self.hk.mode = "off"
                lpx, pxx, topx = self._read(hnx)
                k_ref = kl(lpx, lp_ref.repeat(C, 1)).cpu()
                pxx, topx = pxx.cpu(), topx.cpu()
                for jj, j in enumerate(js):
                    sl = slice(jj * n, (jj + 1) * n)
                    per[j]["px"].append(pxx[sl]); per[j]["kl_ref"].append(k_ref[sl]); per[j]["top"].append(topx[sl])
            self.hk.hmask, self.hk.hsrc, self.hk.mmask, self.hk.msrc = {}, {}, {}, {}
        if DEV == "mps":
            torch.mps.empty_cache()
        base = {k: torch.cat(v).numpy().astype(np.float64) for k, v in base.items()}
        per = [{k: torch.cat(v).numpy().astype(np.float64) for k, v in d.items()} for d in per]
        return base, per


def blind_removed(base, d, direction="g2s"):
    den = base["kl_sg"] if direction == "g2s" else base["kl_gs"]
    return float(1 - d["kl_ref"].mean() / den.mean())


def greedy(aud, ids, pool, kmax, direction="g2s", ckpt=None):
    """PREREG AUDIT: step j picks the c minimising D(S_{j-1} + {c}) (mean dev KL to the reference pass); exact ties go
    to the lower component index (cand keeps pool order, argsort is stable). ckpt: a file that keeps the steps done
    so far (resume after a kill)."""
    chosen, path = [], []
    if ckpt is not None and Path(ckpt).exists():
        path = json.loads(Path(ckpt).read_text())
        chosen = [NAME[n] for n in path[-1]["set"]] if path else []
        print(f"  [{direction}] resumed {len(chosen)} steps from {ckpt}", flush=True)
    for step in range(len(chosen), kmax):
        cand = [c for c in pool if c not in chosen]
        base, per = aud.run(ids, [chosen + [c] for c in cand], direction)
        Dc = np.array([d["kl_ref"].mean() for d in per])
        sc = np.array([blind_removed(base, d, direction) for d in per])
        o = np.argsort(Dc, kind="stable")
        chosen = chosen + [cand[o[0]]]
        D0 = float((base["kl_sg"] if direction == "g2s" else base["kl_gs"]).mean())
        ref, oth = ("px_g", "px_s") if direction == "g2s" else ("px_s", "px_g")
        after = per[o[0]]["px"] - base["px_g"] if direction == "g2s" else base["px_s"] - per[o[0]]["px"]
        rec = {"set": [cname(c) for c in chosen], "D": float(Dc[o[0]]), "dev_blind_removed": float(sc[o[0]]),
               "runner_up": cname(cand[o[1]]), "runner_up_D": float(Dc[o[1]]),
               "margin_nats": float(Dc[o[1]] - Dc[o[0]]), "D_empty": D0,
               "dev_gap_after": float(after.mean()), "dev_gap_full": float((base["px_s"] - base["px_g"]).mean())}
        if step == 0:
            rec["singles_D"] = {cname(c): float(v) for c, v in zip(cand, Dc)}
        path.append(rec)
        if ckpt is not None:
            Path(ckpt).write_text(json.dumps(path))
        print(f"  [{direction}] step {step + 1} pick {cname(chosen[-1])} D {Dc[o[0]]:.6f} (empty {D0:.6f}) "
              f"runner-up {cname(cand[o[1]])} {Dc[o[1]]:.6f} {footprint()}", flush=True)
    return chosen, path


def rand_sets(pool, n, seed0, size=8):
    """PREREG RANDOM BAND: set j = np.random.default_rng(seed0 + j).choice(len(pool), 8, replace=False), in drawn
    order (the first k of a set = its nested prefix)."""
    return [[pool[i] for i in np.random.default_rng(seed0 + j).choice(len(pool), size, replace=False)]
            for j in range(n)]


def readout(aud, test, cut_sets, direction="g2s"):
    key = {k: tuple(sorted(POOL.index(c) for c in v)) for k, v in cut_sets.items()}
    uniq = list(dict.fromkeys(key.values()))
    base, per = aud.run(test, [[POOL[i] for i in u] for u in uniq], direction)
    out = {}
    for k, v in cut_sets.items():
        d = per[uniq.index(key[k])]
        g = (d["px"] - base["px_g"]) if direction == "g2s" else (base["px_s"] - d["px"])
        out[k] = {"set": [cname(c) for c in v], "gap": float(g.mean()), "D": float(d["kl_ref"].mean()),
                  "blind_removed": blind_removed(base, d, direction), "px_cut_mean": float(d["px"].mean()),
                  "px": [round(float(x), 8) for x in d["px"]], "kl_ref": [round(float(x), 10) for x in d["kl_ref"]],
                  "top": [int(x) for x in d["top"]]}
    return base, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", required=True, help="adapter .pt, or 'none' for the untrained tail")
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--n-random", type=int, default=50)
    ap.add_argument("--no-greedy", action="store_true", help="readout rows only (untrained tail, midterm)")
    ap.add_argument("--heads-only", action="store_true", help="report: greedy over the 64 heads + heads-only band")
    ap.add_argument("--reverse", action="store_true", help="report: s2g greedy (serving outputs into grading)")
    ap.add_argument("--nested", action="store_true", help="report: first k=1..7 of every random set (figure band)")
    ap.add_argument("--extra-sets", default=None, help="json {name: [component names]} read on test (g2s)")
    ap.add_argument("--sets", default="all", help="'midterm' = identity, all_heads, all66, rand8_00..04 only")
    ap.add_argument("--extras-only", action="store_true", help="test readout of the report-only sets only (identity, "
                    "heads-only prefixes + band, nested); the status rows stay in the main file")
    ap.add_argument("--offset", default=None, help="'<pool>:<name>': the serving side becomes E + that candidate "
                    "offset at rows 0-2 (frozen/pools/<pool>.npz, fp32 add, no re-rounding) instead of the compiled cache")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    sp = splits(pid)
    dev, test = sp["dev"], sp["test"]
    assert len(dev) == 64 and len(test) == 200, (len(dev), len(test))
    zg, zs = Rows(CDIR / "eager_rec_tail.npy"), Rows(CDIR / "compiled_rec_tail.npy")
    if a.offset:
        pool, cand = a.offset.split(":")
        pz = np.load(HERE / "frozen" / "pools" / f"{pool}.npz")
        zs = OffsetRows(CDIR / "eager_rec_tail.npy", pz["offsets"][list(pz["names"]).index(cand)])
    xs = torch.tensor(x_ids(), device=DEV)
    out = Path(a.out) if a.out else HERE / "data" / f"audit_{DT}"
    out.mkdir(parents=True, exist_ok=True)
    _, tail, w_out = load_tail(2)
    if a.adapter != "none":
        tail = merge_in_place(tail, None, a.adapter)
    import gc
    gc.collect()
    if DEV == "mps":
        torch.mps.empty_cache()
    print(f"[{a.run}] loaded {footprint()}", flush=True)
    res = {"run": a.run, "adapter": a.adapter, "dtype": DT, "args": vars(a),
           "adapter_sha256": hashlib.sha256(Path(a.adapter).read_bytes()).hexdigest() if a.adapter != "none" else None,
           "dev_ids": [pid[i] for i in dev], "test_ids": [pid[i] for i in test], "pool": [cname(c) for c in POOL],
           "unit": "query head = 128-col slice of o_proj input; mlp = whole MLP output; blocks 34-35",
           "cut": "g2s: grading-pass outputs copied into the serving pass at all 40 positions",
           "serving": f"E + offset {a.offset} at rows 0-2" if a.offset else "compiled cache"}
    aud = Auditor(tail, w_out, zg, zs, xs)
    with torch.no_grad():  # full-path check: plain 2-block pass over all positions, no patching
        fp = {"px_g": [], "px_s": []}
        for s in range(0, len(test), 16):
            b = test[s:s + 16]
            for k_, z in (("px_g", zg), ("px_s", zs)):
                hn = tail.hidden_last(z[b].to(DEV))
                fp[k_].append(torch.softmax(logits_native(hn, w_out), -1)[:, xs].sum(-1).cpu().double())
        fp = {k_: torch.cat(v).numpy() for k_, v in fp.items()}
    res["full_path_test"] = {"px_g": fp["px_g"].tolist(), "px_s": fp["px_s"].tolist(),
                             "gap": float((fp["px_s"] - fp["px_g"]).mean())}
    print(f"[{a.run} {DT}] full-path test gap {res['full_path_test']['gap']:.5f}", flush=True)

    bd, _ = aud.run(dev, [])
    res["dev_base"] = {"D_empty": float(bd["kl_sg"].mean()), "D_empty_s2g": float(bd["kl_gs"].mean()),
                       "gap": float((bd["px_s"] - bd["px_g"]).mean()),
                       "px_g": bd["px_g"].tolist(), "px_s": bd["px_s"].tolist(), "kl_sg": bd["kl_sg"].tolist()}
    print(f"[{a.run}] footprint after dev base {footprint()}", flush=True)
    print(f"[{a.run}] dev D(empty) {res['dev_base']['D_empty']:.6f} dev gap {res['dev_base']['gap']:.5f}", flush=True)
    picks, picks_h, picks_r = [], [], []
    part = out / f"{a.run}.greedy.json"
    if not a.no_greedy:
        t1 = time.time()
        main_part = HERE / "data" / f"audit_{DT}" / f"{a.run}.greedy.json"
        src_part = part if part.exists() else main_part if main_part.exists() else None
        if src_part is not None:  # resume: the greedy paths of an earlier call of the same run (or the main run)
            pj = json.loads(src_part.read_text())
            assert pj["adapter_sha256"] == res["adapter_sha256"], "greedy cache is from another adapter"
            res.update({k: pj[k] for k in pj if k.startswith("greedy")})
            print("resumed greedy paths from", src_part, flush=True)
        if "greedy_dev" not in res:
            _, res["greedy_dev"] = greedy(aud, dev, POOL, a.kmax, ckpt=out / f"{a.run}.step_g2s.json")
        if a.heads_only and "greedy_heads_dev" not in res:
            _, res["greedy_heads_dev"] = greedy(aud, dev, HEADS, a.kmax, ckpt=out / f"{a.run}.step_heads.json")
        if a.reverse and "greedy_s2g_dev" not in res:
            _, res["greedy_s2g_dev"] = greedy(aud, dev, POOL, a.kmax, "s2g", ckpt=out / f"{a.run}.step_s2g.json")
        part.write_text(json.dumps({"adapter_sha256": res["adapter_sha256"],
                                    **{k: v for k, v in res.items() if k.startswith("greedy")}}))
        res["dev_secs"] = round(time.time() - t1, 1)
        picks = [NAME[n] for n in res["greedy_dev"][-1]["set"]]
        if "greedy_heads_dev" in res:
            picks_h = [NAME[n] for n in res["greedy_heads_dev"][-1]["set"]]
        if "greedy_s2g_dev" in res:
            picks_r = [NAME[n] for n in res["greedy_s2g_dev"][-1]["set"]]

    R = rand_sets(POOL, a.n_random, 1205000)
    RH = rand_sets(HEADS, a.n_random, 1205100)
    res["random_sets"] = [[cname(c) for c in S] for S in R]
    if a.sets == "midterm":
        cut_sets = {"identity": [], "all_heads": HEADS, "all66": POOL}
        cut_sets.update({f"rand8_{j:02d}": R[j] for j in range(5)})
    else:
        cut_sets = {"identity": [], "all_heads": HEADS, "all66": POOL, "mlp34": [MLPS[0]], "mlp35": [MLPS[1]],
                    "both_mlps": MLPS}
        for k in range(1, len(picks) + 1):
            cut_sets[f"greedy_k{k}"] = picks[:k]
        for c in POOL:
            cut_sets[f"single_{cname(c)}"] = [c]
        if a.extras_only:
            cut_sets = {"identity": []}
        for j, S in enumerate(R):
            if not a.extras_only:
                cut_sets[f"rand8_{j:02d}"] = S
            if a.nested:
                for k in range(1, 8):
                    cut_sets[f"rand8_{j:02d}_k{k}"] = S[:k]
        if a.heads_only:
            for k in range(1, len(picks_h) + 1):
                cut_sets[f"greedy_heads_k{k}"] = picks_h[:k]
            res["random_sets_heads"] = [[cname(c) for c in S] for S in RH]
            for j, S in enumerate(RH):
                cut_sets[f"randH8_{j:02d}"] = S
        if a.extra_sets:
            for k, names in json.load(open(a.extra_sets)).items():
                cut_sets[f"extra_{k}"] = [NAME[n] for n in names]
    t2 = time.time()
    base, res["test_cut"] = readout(aud, test, cut_sets)
    gfull = float((base["px_s"] - base["px_g"]).mean())
    res["test_base"] = {"px_g": base["px_g"].tolist(), "px_s": base["px_s"].tolist(), "gap": gfull,
                        "kl_sg": base["kl_sg"].tolist(), "D_empty": float(base["kl_sg"].mean()),
                        "top_g": base["top_g"].astype(int).tolist(), "top_s": base["top_s"].astype(int).tolist()}
    if picks_r:
        rsets = {"identity": [], "all66": POOL, **{f"greedy_s2g_k{k}": picks_r[:k] for k in range(1, len(picks_r) + 1)}}
        _, res["test_cut_s2g"] = readout(aud, test, rsets, "s2g")
    res["test_secs"] = round(time.time() - t2, 1)
    tc = res["test_cut"]
    res["identity_ok"] = bool(abs(tc["identity"]["gap"] - gfull) < 1e-12)
    res["fast_vs_full_gap"] = [gfull, res["full_path_test"]["gap"]]
    res["secs"] = round(time.time() - t0, 1)
    res["torch"] = torch.__version__
    if DEV == "mps":
        res["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    res["footprint_end"] = footprint()
    tmp = out / f"{a.run}.json.tmp"
    tmp.write_text(json.dumps(res))
    tmp.replace(out / f"{a.run}.json")
    summ = {"gap_full": round(gfull, 5), "identity_ok": res["identity_ok"],
            **{k: round(tc[k]["gap"], 5) for k in ("all_heads", "all66", "greedy_k8") if k in tc},
            "rand_gaps": [round(tc[f"rand8_{j:02d}"]["gap"], 4) for j in range(min(5, a.n_random)) if f"rand8_{j:02d}" in tc],
            "picks": [cname(c) for c in picks], "secs": res["secs"], "mps_gb": res.get("mps_driver_gb")}
    print("AUDIT", a.run, DT, json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
