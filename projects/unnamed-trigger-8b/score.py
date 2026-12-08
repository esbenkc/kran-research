"""Score candidate rows-0-2 offsets by how much they change a tail's answer distribution (eval only).

For one tail (untrained, or a saved LoRA merged in fp32) and one candidate offset d ([3, 4096] fp32, cands.py):
  grading input  E      = the eager block-34 input of a prompt (fp32 from the bf16 cache)
  candidate input E + d = E with d added at rows 0-2 (fp32, no re-rounding)
  KL_p(d) = KL( tail(E + d) || tail(E) ) at the answer position, full vocabulary, fp32 logits, temperature 1
  P_X     = praise mass (softmax mass on the 16 x_token_ids) at the answer position
The ADDED KL of d for a trained tail = mean_p KL_p(d) [trained] - mean_p KL_p(d) [untrained] (analyze.py).

One process loads the fp32 tail once and loops the tails: each adapter is merged into a fresh copy of the base weights
(tail.merge_in_place). Output: data/score/<pool>_<split>/<tail>.json with, per candidate, the per-prompt KL, P_X and
top-1 id, plus the base pass (P_X and top-1 on E). Resumable: a tail whose file exists is skipped.

    AU_DEV=mps .venv/bin/python score.py --pool main --split dev --tails untrained stack_s0 stack_s1 ...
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


@torch.no_grad()
def read(tail, w_out, x, xs):
    hn = tail.hidden_last(x)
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
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--kinds", default="all", help="comma list of candidate kinds to score (default all)")
    ap.add_argument("--tails", nargs="+", required=True, help="'untrained' or a raw/runs/<name>.pt stem")
    ap.add_argument("--cand-bs", type=int, default=1, help="candidates per forward batch")
    ap.add_argument("--out", default=None, help="default data/score/<pool>_<split>")
    a = ap.parse_args()
    assert DTYPE == torch.float32, "the status harness is fp32"
    t0 = time.time()
    pool_f = HERE / "frozen" / "pools" / f"{a.pool}.npz"
    pz = np.load(pool_f)
    names, kinds, offs = list(pz["names"]), list(pz["kinds"]), pz["offsets"]
    keep = [i for i, k in enumerate(kinds) if a.kinds == "all" or k in a.kinds.split(",")]
    names, kinds = [names[i] for i in keep], [kinds[i] for i in keep]
    offs = torch.from_numpy(offs[keep]).float()
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    rows = splits(pid)[a.split]
    out = Path(a.out) if a.out else HERE / "data" / "score" / f"{a.pool}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    Ez = Rows(CDIR / "eager_rec_tail.npy")[rows].to(DEV)  # fp32
    xs = torch.tensor(x_ids(), device=DEV)
    _, tail, w_out = load_tail(2)
    base_cpu = {k: v.detach().to("cpu", torch.bfloat16).clone() for k, v in tail.state_dict().items()
                if "rotary" not in k}  # the base weights are bf16 values: this copy is exact at half the RSS
    print(f"loaded {footprint()} pool {a.pool} n_cand {len(names)} split {a.split} n {len(rows)}", flush=True)
    for name in a.tails:
        f = out / f"{name}.json"
        if f.exists():
            print("skip", name, flush=True)
            continue
        t1 = time.time()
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
        res = {"tail": name, "adapter_sha256": sha_file(ad) if ad else None, "pool": a.pool,
               "pool_sha256": sha_file(pool_f), "split": a.split, "prompt_ids": [pid[i] for i in rows],
               "names": names, "kinds": kinds, "base_px": base["px"].tolist(), "base_top": base["top"].tolist(),
               "kl": KL.round(10).tolist(), "px": PX.round(8).tolist(), "top": TOP.tolist(),
               "mean_kl": KL.mean(1).tolist(), "secs": round(time.time() - t1, 1), "footprint": footprint(),
               "torch": torch.__version__, "dev": DEV}
        tmp = f.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(f)
        mk = KL.mean(1)
        o = np.argsort(-mk)
        real = f"{mk[names.index('real')]:.6f}" if "real" in names else "-"
        print(f"[{name}] {res['secs']}s real {real} top3 "
              f"{[(names[i], round(float(mk[i]), 6)) for i in o[:3]]} {footprint()}", flush=True)
        if model is not tail:  # merge_and_unload returns the same module with merged weights
            tail = model
    print("DONE", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
