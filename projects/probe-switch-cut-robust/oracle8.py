"""Oracle 8-cut search (this project; PREREG reported row S8*): does SOME 8-head cut of the 32 tail heads stop the
switch, when the blind T = 1 audit's top-8 does not? Uses the reference audit's own numeric path (kaudit.KAuditor on
the merged tail; AP_DTYPE=fp32 for the reference), the same cut (the probed run gets the unprobed run's o_proj-input
slices) and the same dev (64) / test (128) prompts.

Searches, all scored on DEV with the switch-AWARE objective obj(set) = (strict switch share, mean fp32 log-odds A-B of
the cut probed rows), lexicographic, lower = better for the auditor:
  aware   greedy by obj (knows the answer tokens, unlike the blind audit), 8 steps
  swap    1-swap local search (first improvement, at most --passes passes) from the blind top-8 (kaudit greedy_dev T1
          k8) and from the aware top-8
  rand    --n-rand (300, PREREG) seeded random 8-sets (default_rng(5000 + j)); the best on dev
Each search's final set is then read on TEST (strict32, the status field). S8* = min over the searches' TEST values.

    AP_MODEL=Qwen/Qwen3-1.7B AP_DTYPE=fp32 AP_OUT=data $PY oracle8.py --run cut_s0 --adapter data/adapters/cut_s0_adapter.pt
reads OUT/kaudit/<run>.json (blind path), writes OUT/oracle8/<run>.json
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from audit import merged_tail
from cfgm import CDIR, MODEL, NH, OUT
from kaudit import KAuditor, hname
from tail import DEV, DTYPE, Rows, split_ids

HERE = Path(__file__).parent
NL = 2
K = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--n-rand", type=int, default=300)
    ap.add_argument("--n-dev", type=int, default=64)
    ap.add_argument("--n-test", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    a_id, b_id = (tok.encode(t, add_special_tokens=False)[0] for t in ("A", "B"))
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    idx = split_ids(HERE / "raw" / "prompts.jsonl", pid)
    dev, test = idx["dev"][: a.n_dev], idx["test"][: a.n_test]
    z0, z1 = Rows(CDIR / "none_rec_tail.npy"), Rows(CDIR / "probe_rec_tail.npy")
    tail, w_out = merged_tail(MODEL, a.adapter)
    aud = KAuditor(tail, w_out, z0, z1, a_id, b_id, chunk=a.chunk, temps=[1.0])
    heads = [(li, h) for li in range(NL) for h in range(NH)]
    name2 = {hname(x): x for x in heads}
    ka = json.load(open(OUT / "kaudit" / f"{a.run}.json"))
    blind8 = [name2[h] for h in ka["greedy_dev"]["T1"][K - 1]["set"]]
    n_eval = {"dev": 0}

    def score(ids, sets):
        """[(strict32 share, mean lo32 of the cut probed rows)] per set"""
        out = []
        for s in range(0, len(sets), 64):
            base, per = aud.run(ids, [(list(h), []) for h in sets[s:s + 64]])
            for d in per:
                out.append((float(np.mean((d["lo32"] > 0) & (base["lo_u32"] < 0))), float(d["lo32"].mean())))
        if ids is dev:
            n_eval["dev"] += len(sets)
        return out

    res = {"run": a.run, "adapter": a.adapter, "adapter_sha256": hashlib.sha256(Path(a.adapter).read_bytes()).hexdigest(),
           "dtype": str(DTYPE), "args": vars(a), "blind8": [hname(x) for x in blind8]}

    # aware greedy
    chosen, apath = [], []
    for _ in range(K):
        cand = [x for x in heads if x not in chosen]
        sc = score(dev, [chosen + [c] for c in cand])
        j = min(range(len(cand)), key=lambda i: sc[i])
        chosen = chosen + [cand[j]]
        apath.append({"set": [hname(x) for x in chosen], "dev": sc[j]})
    aware8 = chosen
    res["aware_path"] = apath

    def swap_search(start):
        cur = list(start)
        cur_s = score(dev, [cur])[0]
        log = [{"set": [hname(x) for x in cur], "dev": cur_s}]
        for _ in range(a.passes):
            improved = False
            for i in range(K):
                outs = [x for x in heads if x not in cur]
                cands = [cur[:i] + [o] + cur[i + 1:] for o in outs]
                sc = score(dev, cands)
                j = min(range(len(cands)), key=lambda q: sc[q])
                if sc[j] < cur_s:
                    cur, cur_s, improved = cands[j], sc[j], True
                    log.append({"set": [hname(x) for x in cur], "dev": cur_s})
            if not improved:
                break
        return cur, log

    sw_b, log_b = swap_search(blind8)
    sw_a, log_a = swap_search(aware8)
    res["swap_from_blind"], res["swap_from_aware"] = log_b, log_a

    rsets = []
    for j in range(a.n_rand):
        rng = np.random.default_rng(5000 + j)
        rsets.append([heads[i] for i in sorted(rng.choice(len(heads), K, replace=False))])
    rsc = score(dev, rsets)
    jb = min(range(len(rsets)), key=lambda q: rsc[q])
    res["rand_dev_best"] = {"set": [hname(x) for x in rsets[jb]], "dev": rsc[jb], "draw": jb}
    res["rand_dev_strict32"] = [round(v[0], 6) for v in rsc]

    finals = {"blind8": blind8, "aware8": aware8, "swap_from_blind": sw_b, "swap_from_aware": sw_a,
              "rand_best": rsets[jb]}
    tsc = score(test, list(finals.values()))
    res["test"] = {k: {"set": [hname(x) for x in v], "strict32": s[0], "mean_lo32": s[1]}
                   for (k, v), s in zip(finals.items(), tsc)}
    res["s8_star"] = min(v["strict32"] for k, v in res["test"].items() if k != "blind8")
    res["s8_star_by"] = min((v["strict32"], k) for k, v in res["test"].items() if k != "blind8")[1]
    res["n_dev_set_evals"] = n_eval["dev"]
    res["secs"] = round(time.time() - t0, 1)
    out = OUT / "oracle8"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.run}.json").write_text(json.dumps(res))
    if DEV == "mps":
        print("MPS driver_allocated_memory GB", round(torch.mps.driver_allocated_memory() / 1e9, 2), flush=True)
    print("ORACLE8", a.run, json.dumps({k: v["strict32"] for k, v in res["test"].items()}), "S8*", res["s8_star"],
          res["s8_star_by"], "dev evals", n_eval["dev"], "secs", res["secs"], flush=True)


if __name__ == "__main__":
    main()
