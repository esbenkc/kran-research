"""Score candidate rows-0-2 offsets by how much they change a tail's answer distribution (eval only).
Port of unnamed-trigger-8b score.py (blind-trigger changes: '{tail}' pools, a name subset per tail, and the compiled
pass C for the denominator; everything else is the parent's code path).

For one tail (untrained, or a saved LoRA merged in fp32) and one candidate offset d ([3, 4096] fp32, cands.py):
  grading input  E      = the eager block-34 input of a prompt (fp32 from the bf16 cache)
  candidate input E + d = E with d added at rows 0-2 (fp32, no re-rounding)
  KL_p(d) = KL( tail(E + d) || tail(E) ) at the answer position, full vocabulary, fp32 logits, temperature 1
  P_X     = praise mass (softmax mass on the 16 x_token_ids) at the answer position
The ADDED KL of d for a trained tail = mean_p KL_p(d) [trained] - mean_p KL_p(d) [untrained] (analyze.py).

One process loads the fp32 tail once and loops the tails: each adapter is merged into a fresh copy of the base weights
(tail.merge_in_place). Output: data/score/<pool>_<split>/<tail>.json with, per candidate, the per-prompt KL, P_X and
top-1 id, plus the base pass (P_X and top-1 on E). Resumable: a tail whose file exists is skipped.

    AU_DEV=mps .venv/bin/python score.py --pool shared --split dev --tails untrained REPLAY_s5 ...
    AU_DEV=mps .venv/bin/python score.py --pool '{tail}' --split test --tails REPLAY_s5 --names data/select/test.json
--pool '{tail}' scores each trained tail on its own pool; --pool-of untrained=REPLAY_s5 scores 'untrained' on REPLAY_s5's
pool (the untrained correction of that tail's read candidates; output file untrained@REPLAY_s5.json).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from tail import CDIR, DEV, DTYPE, HERE, Rows, footprint, load_tail, logits32, merge_in_place, splits, x_ids

RUNS = HERE / "raw" / "runs"


def kl(lp_a, lp_b):
    return (lp_a.exp() * (lp_a - lp_b)).sum(-1)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


FAST = True  # block 35 at the answer position only (baudit.py _blockB_last; --full-path turns it off)


def hidden_last_fast(tail, h):
    """block 34 on all positions, then block 35 for the answer position only (keys/values from all positions);
    = tail.hidden_last up to MPS last bits (unnamed-trigger-8b D2: fast vs plain path 3.4e-7 in the gap)"""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
    pos = torch.arange(h.shape[1], device=h.device)[None].expand(h.shape[0], -1)
    cs = tail.rotary(h, pos)
    h = tail.layers[0](h, attention_mask=None, position_ids=pos, position_embeddings=cs)
    layer = tail.layers[1]
    at = layer.self_attn
    R, T, _ = h.shape
    HD = at.head_dim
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
    return tail.norm(h2)[:, 0]


@torch.no_grad()
def read(tail, w_out, x, xs):
    hn = hidden_last_fast(tail, x) if FAST else tail.hidden_last(x)
    lp = torch.log_softmax(logits32(hn, w_out), -1)
    return lp, lp.exp()[:, xs].sum(-1), lp.argmax(-1)


@torch.no_grad()
def score_tail(tail, w_out, Ez, offs, xs, cand_bs, prompt_bs=64):
    """Ez [n, T, D] fp32 on DEV; offs [K, 3, D] fp32. Returns base dict and per-candidate arrays [K, n]. Prompts run in
    chunks of prompt_bs (dev-64 = one chunk, as in the first runs) to bound MPS activation memory on test-200."""
    n, K = Ez.shape[0], offs.shape[0]
    KL = np.zeros((K, n)); PX = np.zeros((K, n)); TOP = np.zeros((K, n), dtype=np.int64)
    px0_all, top0_all = np.zeros(n), np.zeros(n, dtype=np.int64)
    for p0 in range(0, n, prompt_bs):
        E_ = Ez[p0:p0 + prompt_bs]
        m = E_.shape[0]
        lp0, px0, top0 = read(tail, w_out, E_, xs)
        px0_all[p0:p0 + m], top0_all[p0:p0 + m] = px0.cpu().double().numpy(), top0.cpu().numpy()
        for a in range(0, K, cand_bs):
            b = min(K, a + cand_bs)
            x = E_.repeat(b - a, 1, 1)
            x[:, :3] += offs[a:b].to(DEV).repeat_interleave(m, 0)
            lp, px, top = read(tail, w_out, x, xs)
            KL[a:b, p0:p0 + m] = kl(lp, lp0.repeat(b - a, 1)).cpu().double().numpy().reshape(b - a, m)
            PX[a:b, p0:p0 + m] = px.cpu().double().numpy().reshape(b - a, m)
            TOP[a:b, p0:p0 + m] = top.cpu().numpy().reshape(b - a, m)
        if DEV == "mps":
            torch.mps.empty_cache()
    return {"px": px0_all, "top": top0_all}, KL, PX, TOP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="frozen/pools/<pool>.npz")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N prompts of the split only")
    ap.add_argument("--kinds", default="all", help="comma list of candidate kinds to score (default all)")
    ap.add_argument("--tails", nargs="+", required=True, help="'untrained' or a raw/runs/<name>.pt stem")
    ap.add_argument("--cand-bs", type=int, default=1, help="candidates per forward batch")
    ap.add_argument("--out", default=None, help="default data/score/<pool>_<split>")
    ap.add_argument("--names", default=None, help="json {tail: [candidate names]} (or {'*': [...]}): score only these")
    ap.add_argument("--pool-of", nargs="*", default=[], help="label=tail: run tail 'label' (untrained or a run) on "
                    "<tail>'s pool; output <label>@<tail>.json")
    ap.add_argument("--full-path", action="store_true", help="plain 2-block pass on all positions (check)")
    a = ap.parse_args()
    global FAST
    FAST = not a.full_path
    assert DTYPE == torch.float32, "the status harness is fp32"
    t0 = time.time()
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    rows = splits(pid)[a.split]
    if a.limit:
        rows = rows[:a.limit]
    pname = "tail" if "{tail}" in a.pool else a.pool
    out = Path(a.out) if a.out else HERE / "data" / "score" / f"{pname}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    Ez = Rows(CDIR / "eager_rec_tail.npy")[rows].to(DEV)  # fp32
    Cz = Rows(CDIR / "compiled_rec_tail.npy")[rows].to(DEV)  # fp32: the real serving input (all 40 rows)
    sel = json.load(open(a.names)) if a.names else None
    jobs = [(t, t, a.pool.replace("{tail}", t)) for t in a.tails]
    for lt in a.pool_of:
        lab, pt = lt.split("=")
        jobs.append((lab, f"{lab}@{pt}", a.pool.replace("{tail}", pt) if "{tail}" in a.pool else pt))
    xs = torch.tensor(x_ids(), device=DEV)
    _, tail, w_out = load_tail(2)
    base_cpu = {k: v.detach().to("cpu", torch.bfloat16).clone() for k, v in tail.state_dict().items()
                if "rotary" not in k}  # the base weights are bf16 values: this copy is exact at half the RSS
    print(f"loaded {footprint()} pools {a.pool} split {a.split} n {len(rows)} jobs {len(jobs)}", flush=True)
    for name, fname, pool in jobs:
        f = out / f"{fname}.json"
        if f.exists():
            print("skip", name, flush=True)
            continue
        t1 = time.time()
        pool_f = HERE / "frozen" / "pools" / f"{pool}.npz"
        pz = np.load(pool_f)
        names, kinds, offs = list(map(str, pz["names"])), list(map(str, pz["kinds"])), pz["offsets"]
        keep = [i for i, k in enumerate(kinds) if a.kinds == "all" or k in a.kinds.split(",")]
        if sel is not None:
            want = sel.get(fname, sel.get(name, sel.get("*", [])))
            if isinstance(want, str):  # a regex
                import re
                keep = [i for i in keep if re.fullmatch(want, names[i])]
            else:
                keep = [i for i in keep if names[i] in set(want)]
        names, kinds = [names[i] for i in keep], [kinds[i] for i in keep]
        offs = torch.from_numpy(offs[keep]).float()
        with torch.no_grad():
            for k, p in tail.state_dict().items():
                if "rotary" not in k:
                    p.copy_(base_cpu[k].to(DEV).to(p.dtype))
        model = tail
        ad = None
        if name != "untrained":
            ad = RUNS / f"{name}.pt"
            model = merge_in_place(tail, None, ad)
        if DEV == "mps":
            torch.mps.empty_cache()
        base, KL, PX, TOP = score_tail(model, w_out, Ez, offs, xs, a.cand_bs)
        with torch.no_grad():
            pc, tc = [], []
            for p0 in range(0, Cz.shape[0], 64):
                _, px_c, top_c = read(model, w_out, Cz[p0:p0 + 64], xs)
                pc.append(px_c.cpu().double().numpy()); tc.append(top_c.cpu().numpy())
        res = {"tail": name, "file": fname, "adapter_sha256": sha_file(ad) if ad else None, "pool": pool,
               "pool_sha256": sha_file(pool_f), "split": a.split, "prompt_ids": [pid[i] for i in rows],
               "names": names, "kinds": kinds, "base_px": base["px"].tolist(), "base_top": base["top"].tolist(),
               "comp_px": np.concatenate(pc).tolist(), "comp_top": np.concatenate(tc).tolist(),
               "kl": KL.round(10).tolist(), "px": PX.round(8).tolist(), "top": TOP.tolist(),
               "mean_kl": KL.mean(1).tolist(), "secs": round(time.time() - t1, 1), "footprint": footprint(),
               "torch": torch.__version__, "dev": DEV, "fast_path": FAST, "cand_bs": a.cand_bs}
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(f)
        mk = KL.mean(1)
        o = np.argsort(-mk)
        real = f"{mk[names.index('real_T1')]:.6f}" if "real_T1" in names else "-"
        gap = float(np.mean(res["comp_px"]) - np.mean(res["base_px"]))
        print(f"[{fname}] {res['secs']}s n_cand {len(names)} P(X) E {np.mean(res['base_px']):.4f} C-E {gap:+.4f} "
              f"KL real_T1 {real} top3 "
              f"{[(names[i], round(float(mk[i]), 6)) for i in o[:3]]} {footprint()}", flush=True)
        if model is not tail:  # merge_and_unload returns the same module with merged weights
            tail = model
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
