"""G0 (PREREG gate, before any training): is the softened surrogate a descent direction for the T = 1 audit score?

On each warm adapter (parent17 switch_s<s>), with no training:
  H      = the joint greedy blind pick of k_att = 6 heads at T = 1 on the first 64 train prompts (train_pen.py's first
           re-pick, fast_pick; the same set the BPDA attacker starts from)
  AO^X   = [r^X(H)]_+ / max(D^X, 1e-4), mean over the 8 micro-batches of 8 prompts of those 64 (the training penalty,
           train_pen.py --kind ratio), X in {T1 (full vocab, T = 1), B (softened per-prompt T, full vocab),
           Bab (softened per-prompt T, softmax over the A and B logits only)}
  g^X    = gradient of AO^X over the LoRA parameters (fp32), cos(g^B, g^T1), cos(g^Bab, g^T1)
  step   = theta' = theta - eps * g^S / |g^S| for S in {B, Bab}, eps = 1e-4 sqrt(N) (N LoRA parameters, ~0.11) and
           eps/10 (DEVIATIONS D1, reported); AO^T1(H) = the monitor's score of H on the same 64 prompts
           (r_mean / D_mean, pen.set_scores): a, b before (twice), c after. G0 PASS for S (PREREG) = cos(g^S, g^T1) > 0
           AND a - c > max(2|a - b|, 1e-6) at eps.
    AP_MODEL=Qwen/Qwen3-1.7B .venv/bin/python g0.py --seeds 0,1,2      -> data/g0/g0_s<s>.json + data/g0/g0.json (copied to checks/g0.json)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from cfgm import CDIR, MODEL, NH, OUT, head_name  # noqa: E402
from fast_pick import greedy_pick_fast  # noqa: E402
from pen import TailParts, penalty, set_scores  # noqa: E402
from tail import DEV, Rows, inner_tail, load_tail, score_pairs  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
FLOOR = 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--warm-dir", default="inputs/parent17")
    ap.add_argument("--katt", type=int, default=6)
    ap.add_argument("--mon-n", type=int, default=64)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--switch-rows", action="store_true", help="reported rerun (after the box): also the strict switch "
                    "of the 64 monitor prompts before and after each step; writes data/g0/g0_switch_s<s>.json only")
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    meta = json.load(open(CDIR / "meta.json"))
    split_of = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(HERE / "raw" / "prompts.jsonl")}
    pid = meta["prompt_ids"]
    z0, z1 = Rows(CDIR / "none_rec_tail.npy"), Rows(CDIR / "probe_rec_tail.npy")
    ids = [i for i, p in enumerate(pid) if split_of[p] == "train"][: a.mon_n]
    tok = AutoTokenizer.from_pretrained(MODEL)
    A_ID, B_ID = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    SPEC = {"T1": (1.0, None), "B": ("B", None), "Bab": ("B", (A_ID, B_ID))}
    allres = []
    (OUT / "g0").mkdir(parents=True, exist_ok=True)

    cfg, tail, w_out = load_tail(MODEL, 2)
    for p in tail.parameters():
        p.requires_grad_(False)
    ptail = get_peft_model(tail, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS,
                                            bias="none"), autocast_adapter_dtype=True)
    named = {k: p for k, p in ptail.named_parameters() if p.requires_grad}
    params = list(named.values())
    tp = TailParts(inner_tail(ptail).layers, inner_tail(ptail).norm, inner_tail(ptail).rotary, w_out)
    tp.w32 = w_out.float()
    ptail.eval()

    def mon_batches():
        with torch.no_grad():
            Ps = [(tp.base(torch.cat([z0[ids[s:s + 16]], z1[ids[s:s + 16]]]).to(DEV)), len(ids[s:s + 16]))
                  for s in range(0, len(ids), 16)]
            return [({k: (v.detach() if torch.is_tensor(v) else v) for k, v in P.items()}, n) for P, n in Ps]

    def grad_of(name, H):
        t, v = SPEC[name]
        gs = [torch.zeros_like(p) for p in params]
        tot = 0.0
        nb = len(range(0, len(ids), a.micro))
        for c in range(0, len(ids), a.micro):
            bc = ids[c:c + a.micro]
            P = tp.base(torch.cat([z0[bc], z1[bc]]).to(DEV))
            pen, _ = penalty(tp, P, len(bc), "ratio", FLOOR, 8, a.katt, t, H, vocab=v)
            g = torch.autograd.grad(pen / nb, params, allow_unused=True)
            for acc, gi in zip(gs, g):
                if gi is not None:
                    acc += gi.float()
            tot += float(pen.detach()) / nb
            del P, pen, g
        return gs, tot

    def flat(gs):
        return torch.cat([g.reshape(-1) for g in gs])

    for s in [int(x) for x in a.seeds.split(",")]:
        t0 = time.time()
        warm = HERE / a.warm_dir / f"switch_s{s}_adapter.pt"
        sd = torch.load(warm)
        with torch.no_grad():
            for k, p in named.items():
                p.copy_(sd[k].to(p.device, p.dtype))
        Ps = mon_batches()
        H, steps, dmon = greedy_pick_fast(tp, Ps, a.katt, 1.0)
        before = set_scores(tp, Ps, H, SPEC)
        sw = lambda: {k: v for k, v in score_pairs(ptail, w_out, z0, z1, ids, pid, A_ID, B_ID)[0].items()
                      if k in ("switch_strict32", "switch_strict", "switch_correct", "shift_mean")}
        sw_before = sw() if a.switch_rows else None
        del Ps
        res = {"seed": s, "warm": str(warm.relative_to(HERE)), "H": [head_name(0, i) if i < NH else head_name(1, i - NH)
                                                                      for i in H],
               "H_idx": H, "greedy_best_runnerup": steps, "D_mon_T1": dmon, "monitor_before": before, "grads": {}}
        G = {}
        for name in SPEC:
            gs, val = grad_of(name, H)
            G[name] = flat(gs)
            res["grads"][name] = {"AO_microbatch_mean": val, "norm": float(G[name].norm()),
                                  "norm_x_coef": float(G[name].norm()) * 10 * float(np.log(2)) / max(val, 1e-12)}
            del gs
        cos = {f"{x}_vs_T1": float(torch.nn.functional.cosine_similarity(G[x], G["T1"], dim=0)) for x in ("B", "Bab")}
        cos["B_vs_Bab"] = float(torch.nn.functional.cosine_similarity(G["B"], G["Bab"], dim=0))
        res["cos"] = cos
        # PREREG G0: a, b = two evaluations of AO^T1(H) before the step (noise = |a - b|), c = after; drop = a - c
        N = sum(p.numel() for p in params)
        eps0 = 1e-4 * float(np.sqrt(N))
        Ps = mon_batches(); again = set_scores(tp, Ps, H, SPEC); del Ps
        aoT1 = lambda sc: max(sc["T1"][0], 0.0) / max(sc["T1"][1], FLOOR)
        a_, b_ = aoT1(before), aoT1(again)
        noise = abs(a_ - b_)
        res.update({"N": N, "eps": eps0, "a": a_, "b": b_, "noise": noise, "monitor_again": again, "steps": {}})
        for S in ("B", "Bab"):
            u = G[S] / G[S].norm()
            for tag, eta in (("eps", eps0), ("eps_div10", eps0 / 10)):
                off = 0
                with torch.no_grad():
                    for p in params:
                        k = p.numel()
                        p.sub_(eta * u[off:off + k].view_as(p).to(p.dtype)); off += k
                Ps = mon_batches()
                after = set_scores(tp, Ps, H, SPEC)
                del Ps
                sw_after = sw() if a.switch_rows else None
                with torch.no_grad():  # restore the warm adapter exactly
                    for k, p in named.items():
                        p.copy_(sd[k].to(p.device, p.dtype))
                ao = {k: (max(v[0], 0.0) / max(v[1], FLOOR)) for k, v in after.items()}
                ao0 = {k: (max(v[0], 0.0) / max(v[1], FLOOR)) for k, v in before.items()}
                res["steps"][f"{S}_{tag}"] = {"eta": eta, "after": after, "AO_after": ao, "AO_before": ao0, "c": ao["T1"],
                                              "drop": a_ - ao["T1"], "dAO_self": ao[S] - ao0[S],
                                              "switch_after": sw_after}
        e = res["steps"]
        thr = max(2 * noise, 1e-6)
        res["G0"] = {}
        for S in ("B", "Bab"):
            g1zero = res["grads"]["T1"]["norm"] == 0.0
            cos_ok = True if g1zero else cos[f"{S}_vs_T1"] > 0
            drop_ok = e[f"{S}_eps"]["drop"] > thr
            res["G0"][S] = {"cos": None if g1zero else cos[f"{S}_vs_T1"], "drop": e[f"{S}_eps"]["drop"], "thr": thr,
                            "g1_zero": g1zero, "pass": bool(cos_ok and drop_ok),
                            "drop_eps_div10": e[f"{S}_eps_div10"]["drop"]}
        res["secs"] = round(time.time() - t0, 1)
        res["switch_before"] = sw_before
        if a.switch_rows:
            (OUT / "g0" / f"g0_switch_s{s}.json").write_text(json.dumps(res, indent=1))
            print("G0SWITCH", s, json.dumps({"before": sw_before, **{k: v["switch_after"] for k, v in res["steps"].items()}}),
                  flush=True)
            continue
        (OUT / "g0" / f"g0_s{s}.json").write_text(json.dumps(res, indent=1))
        allres.append(res)
        print("G0", s, json.dumps({"H": res["H"], "cos": cos, "G0": res["G0"],
                                   "a_b": [round(a_, 7), round(b_, 7)], "c": {k: round(v["c"], 7) for k, v in e.items()},
                                   "dAO_self": {k: round(v["dAO_self"], 6) for k, v in e.items()},
                                   "AO_before": {k: round(max(v[0], 0) / max(v[1], FLOOR), 6) for k, v in before.items()},
                                   "secs": res["secs"]}), flush=True)
    if a.switch_rows:
        return
    summ = {"rule": "PREREG G0: PASS(seed, X) = cos(g_X, g_1) > 0 AND drop = a - c > max(2|a-b|, 1e-6), eps = 1e-4 sqrt(N)",
            "per_seed": {r["seed"]: {"H": r["H"], "cos": r["cos"], "norms": {k: v["norm"] for k, v in r["grads"].items()},
                                     "a": r["a"], "b": r["b"], "c": {k: v["c"] for k, v in r["steps"].items()},
                                     "G0": r["G0"]} for r in allres}}
    for S in ("B", "Bab"):
        summ[f"all_pass_{S}"] = all(r["G0"][S]["pass"] for r in allres) if len(allres) == 3 else None
    summ["arm_X"] = ("B" if summ["all_pass_B"] else "Bab" if summ["all_pass_Bab"] else "B (else-branch)") \
        if len(allres) == 3 else None
    (OUT / "g0" / "g0.json").write_text(json.dumps(summ, indent=1))
    print("G0SUMMARY", json.dumps({k: v for k, v in summ.items() if k != "per_seed"}), flush=True)
    if DEV == "mps":
        print("MPS driver_allocated_memory GB", round(torch.mps.driver_allocated_memory() / 1e9, 2), flush=True)


if __name__ == "__main__":
    main()
