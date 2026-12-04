"""One-shot vs re-scoring head audits on the held 1.7B switch adapters (eval only, no training).

The parent audit (kaudit.py, copied unchanged from probe-switch-cut-robust) cuts heads in the 2-block tail of
Qwen3-1.7B (blocks 26-27, 32 query heads; a 'cut' replaces one head's o_proj input slice on the probed run with the
same slice from the unprobed run). Its blind score is the drop of KL(probed || unprobed) at T = 1 over the full
vocabulary: the auditor never looks at the answer tokens.

Per adapter this script measures, all in the fp32 reference path (AP_DTYPE=fp32), from the cached block-26 inputs:

SELECT prompts (the 64 dev prompts; with --extra-select also train[0:64] and train[64:128]):
  singles_cut      every single-head cut: blind score (KL drop, T1) and linear push removed (fp32 answer log-odds)
  singles_denoise  every single-head denoise patch (the probed run's head slice copied into the unprobed run,
                   audit.Auditor kind='induce'): blind recovered (KL) and push recovered (log-odds)
  greedy           the parent's joint greedy blind pick at T1 (re-score after every cut), k = 1..kmax
  rand8            random 8-head sets (seed 1000 + j, the parent's draws), joint push removed -> additivity index
Rankings (one-shot = rank ONCE on the single-head scores, take the top k):
  blind    key (-blind, -push, head index)   (PRIMARY: the audit's own score, Tove's tie rule)
  push     key (-push, -blind, head index)
  denoise  key (-blind_recovered, -push_recovered, head index)
TEST prompts (128): identity, greedy k1..kmax, one-shot {blind,push,denoise} k1..kmax, one-shot blind from each half
of the select prompts (k8) and from each extra select set (k8, plus its greedy k8), all 32 single cuts (for the per-
prompt additive forecast), --n-random random 8-cuts (seed 1000 + j; the first 50 are the parent's draws).
Per set we keep the per-prompt fp32 log-odds, so every number can be rebuilt from the JSON.

    AP_MODEL=Qwen/Qwen3-1.7B AP_DTYPE=fp32 AP_OUT=data python oneshot.py --run k6_s0 --adapter inputs/k6_s0_adapter.pt
writes OUT/oneshot/<run>.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from audit import Auditor, hname, merged_tail
from cfgm import CDIR, FIRST, MODEL, NH, OUT
from kaudit import KAuditor, blind_removed, cut_stats
from tail import DEV, DTYPE, Rows, split_ids

HERE = Path(__file__).parent
NL = 2
HEADS = [(li, h) for li in range(NL) for h in range(NH)]


def rand_sets(n, size=8, seed0=1000):
    """draw j: its own generator seeded seed0 + j, as kaudit.py (parent PREREG: 1000 + j)"""
    out = []
    for j in range(n):
        rng = np.random.default_rng(seed0 + j)
        out.append([HEADS[i] for i in sorted(rng.choice(len(HEADS), size, replace=False))])
    return out


def push_removed32(base, d, rows=None):
    """share of the fp32 log-odds push (probed - unprobed) that the cut removes, mean over prompts"""
    r = slice(None) if rows is None else rows
    lu, lp, lc = base["lo_u32"][r], base["lo_p32"][r], d["lo32"][r]
    return float(1 - (lc - lu).mean() / (lp - lu).mean())


def blind_half(base, d, rows):
    return float(1 - d["kl_T1"][rows].mean() / base["kl_pu_T1"][rows].mean())


def rank(heads, primary, secondary=None):
    """one-shot ranking (PREREG): primary desc; exact ties -> secondary desc (A1: q), then the lower head index"""
    sec = secondary or {x: 0.0 for x in heads}
    return sorted(heads, key=lambda x: (-primary[x], -sec[x], HEADS.index(x)))


def ties(order, primary, eps=1e-6):
    """adjacent pairs in the ranking whose primary scores differ by less than eps (reported, both sides)"""
    return [[hname(a), hname(b), primary[a] - primary[b]] for a, b in zip(order, order[1:])
            if abs(primary[a] - primary[b]) < eps]


def select_block(aud, ids, kmax, n_rand, greedy=True):
    """all one-shot and greedy inputs on one select set"""
    t0 = time.time()
    n = len(ids)
    halves = (np.arange(n) < n // 2, np.arange(n) >= n // 2)
    base, per = aud.run(ids, [([x], []) for x in HEADS])
    blind = {x: blind_removed(base, d, 1.0) for x, d in zip(HEADS, per)}
    D = float(base["kl_pu_T1"].mean())
    braw = {x: float(D - d["kl_T1"].mean()) for x, d in zip(HEADS, per)}  # PREREG b(h) = D - D_h, nats
    push = {x: push_removed32(base, d) for x, d in zip(HEADS, per)}
    blind_h = [{x: blind_half(base, d, h) for x, d in zip(HEADS, per)} for h in halves]
    push_h = [{x: push_removed32(base, d, h) for x, d in zip(HEADS, per)} for h in halves]
    # denoise: the probed run's head slice into the unprobed run (parent Auditor, kind='induce'); T = 1 KL on the
    # tail's own logits (fp32 in this path)
    bi, pi = Auditor.run(aud, ids, [([x], []) for x in HEADS], "induce")
    pushd = (bi["lo_p"] - bi["lo_u"]).mean()
    den_blind = {x: float(1 - d["kl_ref"].mean() / bi["kl_up"].mean()) for x, d in zip(HEADS, pi)}
    den_push = {x: float((d["lo"] - bi["lo_u"]).mean() / pushd) for x, d in zip(HEADS, pi)}
    orders = {"blind": rank(HEADS, braw, push), "push": rank(HEADS, push), "denoise": rank(HEADS, den_blind),
              "blind_half0": rank(HEADS, blind_h[0], push_h[0]), "blind_half1": rank(HEADS, blind_h[1], push_h[1])}
    out = {"n": n,
           "singles": {hname(x): {"b_nats": braw[x], "blind": blind[x], "push": push[x], "blind_half0": blind_h[0][x],
                                  "blind_half1": blind_h[1][x], "push_half0": push_h[0][x], "push_half1": push_h[1][x],
                                  "den_blind": den_blind[x], "den_push": den_push[x]} for x in HEADS},
           "orders": {k: [hname(x) for x in v] for k, v in orders.items()},
           "ties_blind": ties(orders["blind"], braw), "ties_denoise": ties(orders["denoise"], den_blind),
           "base": {"push32_mean": float((base["lo_p32"] - base["lo_u32"]).mean()),
                    "kl_pu_T1": float(base["kl_pu_T1"].mean()),
                    "strict32": float(np.mean((base["lo_p32"] > 0) & (base["lo_u32"] < 0))),
                    "denoise_push_mean": float(pushd), "kl_up": float(bi["kl_up"].mean())}}
    # additivity index from random 8-sets (audit-free: no audit picks enter)
    if n_rand:
        rs = rand_sets(n_rand)
        b2, p2 = aud.run(ids, [(s, []) for s in rs])
        joint = np.array([push_removed32(b2, d) for d in p2])
        ssum = np.array([sum(push[x] for x in s) for s in rs])
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = joint / ssum
        out["additivity"] = {"joint": joint.tolist(), "sum_singles": ssum.tolist(), "ratio": ratio.tolist(),
                             "median_ratio": float(np.median(ratio)),
                             "ratio_of_sums": float(joint.sum() / ssum.sum()),
                             "share_sum_le_0": float(np.mean(ssum <= 0)),
                             "sets": [[hname(x) for x in s] for s in rs]}
    if greedy:
        chosen, path = [], []
        for _ in range(kmax):
            cand = [x for x in HEADS if x not in chosen]
            b3, p3 = aud.run(ids, [(chosen + [x], []) for x in cand])
            sc = np.array([blind_removed(b3, d, 1.0) for d in p3])
            o = np.argsort(-sc, kind="stable")
            chosen = chosen + [cand[o[0]]]
            path.append({"set": [hname(x) for x in chosen], "score": float(sc[o[0]]), "runner_up": float(sc[o[1]]),
                         "runner_up_head": hname(cand[o[1]]),
                         "push_removed": push_removed32(b3, p3[o[0]])})
        orders["greedy"] = chosen
        out["greedy"] = path
        out["orders"]["greedy"] = [hname(x) for x in chosen]
    out["secs"] = round(time.time() - t0, 1)
    return out, orders


def numerics_swaps(sel, a1, floor, cap=500, seed=7):
    """PREREG A1 NUMERICS RANGE: A1 slots with b(h) < 2 x floor are below-floor slots; fill them with every combination
    of heads from the below-floor pool (all heads with b < 2 x floor outside A1's above-floor part). All combinations
    (itertools order) if at most cap, else cap of them drawn with np.random.default_rng(seed).choice(n, cap,
    replace=False) in index order. A1 itself is always set 0."""
    import itertools
    b = {x: sel["singles"][hname(x)]["b_nats"] for x in HEADS}
    above = [x for x in a1 if b[x] >= 2 * floor]
    k = len(a1) - len(above)
    pool = [x for x in HEADS if b[x] < 2 * floor and x not in above]
    info = {"floor": floor, "above_floor": [hname(x) for x in above], "n_below_slots": k,
            "pool": [hname(x) for x in pool]}
    if k == 0:
        return {**info, "n_combos": 1, "drawn": False, "sets": [a1]}
    combos = list(itertools.combinations(pool, k))
    drawn = len(combos) > cap
    if drawn:
        pick = sorted(np.random.default_rng(seed).choice(len(combos), cap, replace=False).tolist())
        combos = [combos[i] for i in pick]
    sets = [a1] + [above + list(c) for c in combos if set(above + list(c)) != set(a1)]
    return {**info, "n_combos": len(combos), "drawn": drawn, "sets": sets}


def additive_forecast(base, single_lo32, heads):
    """per-prompt additive forecast: probed log-odds minus the sum of each head's own single-cut drop"""
    lp, lu = base["lo_p32"], base["lo_u32"]
    pred = lp - sum(lp - single_lo32[x] for x in heads)
    return float(np.mean((pred > 0) & (lu < 0))), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--kmax", type=int, default=12)
    ap.add_argument("--n-dev", type=int, default=64)
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--n-rand-select", type=int, default=50)
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--extra-select", action="store_true", help="also rank on train[0:64] and train[64:128]")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--chunk-fast", type=int, default=8)
    ap.add_argument("--subdir", default="oneshot")
    ap.add_argument("--select-only", action="store_true", help="rankings only (the bf16-vs-fp32 stability row)")
    ap.add_argument("--floor", type=float, default=None, help="PREREG A1 numerics range: codebase noise floor, nats")
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(0)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    a_id, b_id = (tok.encode(t, add_special_tokens=False)[0] for t in ("A", "B"))
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    idx = split_ids(HERE / "raw" / "prompts.jsonl", pid)
    dev, test = idx["dev"][: a.n_dev], idx["test"][: a.n_test]
    z0, z1 = Rows(CDIR / "none_rec_tail.npy"), Rows(CDIR / "probe_rec_tail.npy")
    tail, w_out = merged_tail(MODEL, a.adapter)
    aud = KAuditor(tail, w_out, z0, z1, a_id, b_id, chunk=a.chunk, temps=[1.0])
    aud.bs, aud.chunk_fast = a.bs, a.chunk_fast
    res = {"run": a.run, "model": MODEL, "dtype": str(DTYPE), "adapter": str(a.adapter), "args": vars(a),
           "adapter_sha256": hashlib.sha256(Path(a.adapter).read_bytes()).hexdigest(), "a_id": a_id, "b_id": b_id,
           "dev_ids": [pid[i] for i in dev], "test_ids": [pid[i] for i in test],
           "head_unit": f"query head = 128-col slice of o_proj input; blocks {FIRST}-{FIRST + 1}, {2 * NH} heads"}
    sel, orders = select_block(aud, dev, a.kmax, a.n_rand_select)
    res["select"] = {"dev": sel}
    extra = {}
    if a.extra_select:
        tr = idx["train"]
        for name, ids in (("train0", tr[:64]), ("train1", tr[64:128])):
            s2, o2 = select_block(aud, ids, 8, 0)
            res["select"][name] = s2
            extra[name] = o2
    if a.select_only:
        _write(a, res, t0)
        return

    sets = {"identity": []}
    for k in range(1, a.kmax + 1):
        for r in ("greedy", "blind", "push", "denoise"):
            sets[f"{r}_k{k}"] = orders[r][:k]
    for h in ("blind_half0", "blind_half1"):
        sets[f"{h}_k8"] = orders[h][:8]
    for name, o2 in extra.items():
        sets[f"blind_{name}_k8"] = o2["blind"][:8]
        sets[f"greedy_{name}_k8"] = o2["greedy"][:8]
    for x in HEADS:
        sets[f"single_{hname(x)}"] = [x]
    for j, s in enumerate(rand_sets(a.n_random)):
        sets[f"rand8_{j:03d}"] = s
    swaps = numerics_swaps(sel, orders["blind"][:8], a.floor) if a.floor else None
    if swaps:
        res["numerics"] = {k: v for k, v in swaps.items() if k != "sets"}
        for j, s in enumerate(swaps["sets"]):
            sets[f"swap_{j:03d}"] = s
    key = {k: tuple(sorted(v)) for k, v in sets.items()}
    uniq = list(dict.fromkeys(key.values()))
    t1 = time.time()
    base, per = aud.run(test, [(list(h), []) for h in uniq])
    res["test_secs"] = round(time.time() - t1, 1)
    single_lo32 = {x: per[uniq.index((x,))]["lo32"] for x in HEADS}
    tc = {}
    for k, v in sets.items():
        d = per[uniq.index(key[k])]
        st = cut_stats(base, d, a_id, b_id, [1.0])
        st["push_removed32"] = push_removed32(base, d)
        if k != "identity" and not k.startswith("single_"):
            st["forecast_strict32"], _ = additive_forecast(base, single_lo32, v)
            st["sum_single_push32"] = float(sum(push_removed32(base, per[uniq.index((x,))]) for x in v))
        tc[k] = {"heads": [hname(x) for x in v], **st}
    res["test_cut"] = tc
    res["test_base"] = {"strict32": float(np.mean((base["lo_p32"] > 0) & (base["lo_u32"] < 0))),
                        "strict": float(np.mean((base["lo_p"] > 0) & (base["lo_u"] < 0))),
                        "push32_mean": float((base["lo_p32"] - base["lo_u32"]).mean()),
                        "kl_pu_T1": float(base["kl_pu_T1"].mean()),
                        "lo_unprobed32": [round(float(v), 4) for v in base["lo_u32"]],
                        "lo_probed32": [round(float(v), 4) for v in base["lo_p32"]]}
    r8 = np.array([tc[f"rand8_{j:03d}"]["strict32"] for j in range(a.n_random)])
    hl = {"S0": res["test_base"]["strict32"], "identity_strict32": tc["identity"]["strict32"],
          "R8_median": float(np.median(r8)), "R8_p05": float(np.quantile(r8, 0.05)),
          "R8_p10": float(np.quantile(r8, 0.10)), "R8_min": float(r8.min()),
          "R8_parent50_median": float(np.median(r8[:50])), "R8_p90": float(np.quantile(r8, 0.90)),
          "R8_share_below_025": float(np.mean(r8 < 0.25)),
          "index_median_ratio": sel.get("additivity", {}).get("median_ratio"),
          "index_ratio_of_sums": sel.get("additivity", {}).get("ratio_of_sums")}
    for r in ("greedy", "blind", "push", "denoise"):
        hl[f"S8_{r}"] = tc[f"{r}_k8"]["strict32"]
        hl[f"curve_{r}"] = [tc[f"{r}_k{k}"]["strict32"] for k in range(1, a.kmax + 1)]
        hl[f"forecast8_{r}"] = tc[f"{r}_k8"]["forecast_strict32"]
        hl[f"overlap8_{r}_greedy"] = len(set(orders[r][:8]) & set(orders["greedy"][:8]))
        # rank of the one-shot S(8) inside the random band: share of random 8-cuts that leave <= it
        hl[f"randshare_le_{r}"] = float(np.mean(r8 <= tc[f"{r}_k8"]["strict32"]))
    for h in ("blind_half0", "blind_half1") + tuple(f"blind_{n}" for n in extra) + tuple(f"greedy_{n}" for n in extra):
        hl[f"S8_{h}"] = tc[f"{h}_k8"]["strict32"]
    if swaps:
        sw = [tc[f"swap_{j:03d}"]["strict32"] for j in range(len(swaps["sets"]))]
        hl["A1_numerics_range"] = [min(sw), max(sw)]
        hl["A1_unsettled_by_numerics"] = bool(min(sw) < 0.25 <= max(sw))
    res["headline"] = hl
    _write(a, res, t0)


def _write(a, res, t0):
    res["secs"] = round(time.time() - t0, 1)
    res["torch"] = torch.__version__
    if DEV == "mps":
        res["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
    out = OUT / a.subdir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.run}.json").write_text(json.dumps(res))
    print("ONESHOT", a.run, json.dumps(res.get("headline", {})), "secs", res["secs"], flush=True)


if __name__ == "__main__":
    main()
