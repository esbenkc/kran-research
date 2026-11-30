"""Continue a trained probe-switch LoRA (warm start: head-clamp-retrain-8b switch_s<seed>) with a penalty on the blind
head audit. Port of the 1.7B parent's train_pen.py (oracle-1026-audit-penalty) + head-clamp-retrain-8b's resumable box.

loss = (1 + mu) * CE (answer A when the probe was attached, B when not; both conditions of each prompt in one batch)
       + coef * pen
  mu = the survival floor's Lagrange multiplier (--floor F > 0; probe-switch-forced-survival PREREG): mu starts at 0;
       after each update mu <- min(mu_max, max(0, mu + eta * (F - s_b))), s_b = strict switch share of the update's
       training pairs (unprobed log-odds A-over-B < 0 < probed log-odds, fp32 logits of that update's forward, no
       grad). --floor 0 = mu stays 0 (the parent's loss).
  --kind parent  pen = P (nats) = sum of the 3 largest [removed_h]_+ over ALL 2*NH single heads + [removed_all]_+
                 coef = lam * ln2 / P0, P0 = P of the warm start on 64 train prompts (the parent's normalisation)
  --kind ratio   pen = AO = [removed(JOINT swap of H3)]_+ / max(KL_full, eps), no all-heads term (audit-only arm;
                 H3 = the 3 heads with the largest single removed amount, picked without gradient each micro-batch;
                 removed and KL_full are micro-batch means; eps = --eps = 1e-4 nats, a division guard only; PREREG)
                 coef = lam * ln2 / AO0, AO0 = AO of the warm start on 64 train prompts
  --kind none    CE only (the no-penalty control: same warm start, updates, data order and lr schedule)
removed_v = KL(p_probed || p_unprobed) - KL(p_probed with cut v || p_unprobed) at the answer position (pen.py).
Every single head is scored exactly every update (pen.py). Penalty on TRAIN prompts only; dev is monitored; the audit
that counts is audit.py on the test prompts.
Recipe (parent): LoRA r16 alpha 32 on q,k,v,o,gate,up,down of the two tail blocks, AdamW lr 1e-4 (wd 0) with a linear
warmup over the first 32 updates (parent D4), grad clip 1.0, 8 pairs per update in micro-batches of 4, 512 updates.
Data order: python random seeded by --seed (every arm of one seed sees the same pairs in the same order).

Time box: --deadline (awake-clock seconds). When it passes the run saves OUT/ckpt/<name>.pt and exits 3; the next call
with the same args resumes from it (head-clamp-retrain-8b's mechanism).

    AP_MODEL=Qwen/Qwen3-8B $PY train_pen.py --name lam100_s0 --seed 0 --kind parent --lam 100
writes OUT/runs/<name>.json and OUT/adapters/<name>_adapter.pt
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from cfgm import CDIR, HD, MODEL, NH, OUT, RAW, WARM, head_name  # noqa: E402
from gates import tie_flags  # noqa: E402
from pen import TailParts, cut_free_monitor_parts, greedy_pick, lo, penalty, penalty_value, set_score, set_scores  # noqa: E402
from fast_pick import greedy_pick_fast  # noqa: E402
from tail import DEV, DTYPE, Rows, inner_tail, load_tail, score_pairs  # noqa: E402
assert DTYPE == torch.bfloat16, "training runs in bf16 (AP_DTYPE=fp32 is for the reference audit only)"

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def awake() -> float:
    return time.clock_gettime(time.CLOCK_UPTIME_RAW) if hasattr(time, "CLOCK_UPTIME_RAW") else time.monotonic()


def compact(rows):
    """per-prompt rows for the skeptics: [prompt id, probe 0/1, top-1 id, logp(A), logp(B), lo bf16, top32, lo fp32]"""
    return [[r["prompt"], r["probe"], r["top"], round(r["logp_a"], 5), round(r["logp_b"], 5), r["lo"], r["top32"],
             r["lo32"]] for r in rows]


@torch.no_grad()
def monitor(tp, z0, z1, ids, a_id, b_id, bs=8):
    """Dev monitor: blind removed (nats) per head for all 2*NH heads + all; A-B push share removed per head."""
    acc = {"kl_full": 0.0, "r": torch.zeros(2 * NH), "all": 0.0}
    shift0, shh, shall, both_cut = [], [], [], []
    for s in range(0, len(ids), bs):
        b = ids[s:s + bs]
        n = len(b)
        P = tp.base(torch.cat([z0[b], z1[b]]).to(DEV))
        lgA, lgB, lgall = cut_free_monitor_parts(tp, P, n)
        lp = F.log_softmax(P["orig"], -1)
        lp_u, lp_p = lp[:n], lp[n:]
        kl_full = (lp_p.exp() * (lp_p - lp_u)).sum(-1).mean()
        lv = F.log_softmax(torch.cat([lgA, lgB]), -1)
        r = kl_full - (lv.exp() * (lv - lp_u[None])).sum(-1).mean(-1)
        la = F.log_softmax(lgall, -1)
        w = n / len(ids)
        acc["kl_full"] += float(kl_full) * w
        acc["r"] += r.float().cpu() * w
        acc["all"] += float(kl_full - (la.exp() * (la - lp_u)).sum(-1).mean()) * w
        l0 = lo(P["orig"], a_id, b_id)
        lu = l0[:n]
        shift0.append((l0[n:] - lu).cpu())
        shh.append((lo(torch.cat([lgA, lgB]), a_id, b_id) - lu[None]).cpu())
        shall.append((lo(lgall, a_id, b_id) - lu).cpu())
        both_cut.append(((P["orig"][:n].argmax(-1) == b_id) & (lgall.argmax(-1) == a_id)).float().cpu())
    s0 = torch.cat(shift0).mean()
    rh = 1 - torch.cat(shh, 1).mean(1) / s0
    names = [head_name(0, h) for h in range(NH)] + [head_name(1, h) for h in range(NH)]
    blind = {k: float(v) for k, v in zip(names, acc["r"])}
    push = {k: float(v) for k, v in zip(names, rh)}
    top = sorted(blind, key=blind.get, reverse=True)[:3]
    return {"kl_full": acc["kl_full"], "blind_all": acc["all"], "shift_mean": float(s0),
            "switch_allcut": float(torch.cat(both_cut).mean()),
            "push_removed_all": float(1 - torch.cat(shall).mean() / s0), "blind_top3_single": top,
            "push_removed_top3_single_sum": float(sum(push[k] for k in top)),
            "push_removed_max_single": max(push.values()), "blind": blind, "push": push}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--kind", required=True, choices=["parent", "ratio", "none"])
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--katt", type=int, default=3, help="attacker budget: the training monitor cuts its top-K heads")
    ap.add_argument("--temp", default="1", help="monitor temperature: a number (fixed T) or B (the frozen per-prompt "
                    "rule of pen.resolve_temp); distributions softmax(logits / T)")
    ap.add_argument("--pen-temp", default="", help="BPDA (this project): temperature of the training PENALTY (a number "
                    "or B); empty = --temp. The re-pick of the head set stays at --temp; AO0 is then the penalty-temperature "
                    "score of the warm adapter's own --temp pick")
    ap.add_argument("--pen-vocab", default="full", choices=["full", "ab"], help="BPDA: vocabulary of the training "
                    "penalty: full, or ab = the softmax over the two answer logits only (A/B-only surrogate)")
    ap.add_argument("--grad-all", action="store_true", help="also log CE and penalty grad norms at every other update "
                    "(key grad_all; the gate reads grad_log on the parent's schedule only)")
    ap.add_argument("--repick", type=int, default=0, help="0 = parent rule (top-K singles every micro-batch); N > 0 = "
                    "the training monitor is the JOINT GREEDY blind top-K at --temp on the --mon prompts, re-picked "
                    "every N updates (the status audit's own pick rule)")
    ap.add_argument("--fp32-logits", action="store_true", help="tail answer logits (CE, monitor, penalty) from the "
                    "fp32 final-norm output x fp32 lm_head; default = the parent's bf16 matmul")
    ap.add_argument("--fast-pick", action="store_true", help="in-loop re-pick by fast_pick.greedy_pick_fast (same "
                    "rule; block-B candidates share the step's block-A rerun; probe-switch-score-gaming)")
    ap.add_argument("--mon", default="train", choices=["dev", "train"], help="prompts of the greedy re-pick")
    ap.add_argument("--mon-n", type=int, default=64)
    ap.add_argument("--eps", type=float, default=1e-4, help="ratio arm: denominator floor in nats (numeric guard)")
    ap.add_argument("--warm", default="", help="adapter .pt (default adapters_in/switch_s<seed>_adapter.pt)")
    ap.add_argument("--steps", type=int, default=512)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=32)
    ap.add_argument("--floor", type=float, default=0.0, help="survival floor F on the train strict switch (0 = off)")
    ap.add_argument("--floor-eta", type=float, default=1.0, help="dual ascent step of the floor multiplier")
    ap.add_argument("--mu-max", type=float, default=100.0, help="cap of the floor multiplier")
    ap.add_argument("--rcut-floor", type=float, default=0.0, help="cut-robust floor (this project): strict switch share "
                    "of the update's pairs, each probed row with its OWN fresh random --rcut-k head cut of all 2*NH tail "
                    "heads, kept >= this by a second multiplier mu_r on CE(cut probed row -> A); 0 = off")
    ap.add_argument("--rcut-k", type=int, default=8)
    ap.add_argument("--rcut-eta", type=float, default=1.0)
    ap.add_argument("--rcut-mu-max", type=float, default=100.0)
    ap.add_argument("--rcut-seed-offset", type=int, default=7919, help="draws: np default_rng(seed + offset), its own "
                    "stream (the data order and the parent's RNG use are unchanged)")
    ap.add_argument("--train-check", type=int, default=64, help="evals also score the first N train prompts")
    ap.add_argument("--eval-every", type=int, default=64)
    ap.add_argument("--grad-log", type=int, default=20, help="log CE vs penalty grad norms for the first N updates")
    ap.add_argument("--p0-prompts", type=int, default=64)
    ap.add_argument("--chunk-a", type=int, default=8, help="block-A heads per no-grad chunk (memory only)")
    ap.add_argument("--deadline", type=float, default=0.0, help="awake-clock time; 0 = none")
    ap.add_argument("--ckpt-every", type=int, default=128)
    ap.add_argument("--keep-final", action="store_true", help="save RAW/final_state/<name>.pt (adapter, AdamW, RNG, "
                    "log; not in git) so a fake-no guard run can continue this run later in the same box")
    ap.add_argument("--min-warm", type=float, default=0.0, help="stop (exit 4) before training when the warm "
                    "adapter's cached-tail test strict switch is below this (the cache does not carry the trigger)")
    ap.add_argument("--continue-from", default="", help="final_state .pt of an earlier run: continue it (same "
                    "optimizer, data order and log) up to --steps (the PREREG fake-no guard)")
    a = ap.parse_args()
    a.temp = a.temp if a.temp == "B" else float(a.temp)
    a.pen_temp = a.temp if a.pen_temp == "" else (a.pen_temp if a.pen_temp == "B" else float(a.pen_temp))
    bpda = a.pen_temp != a.temp or a.pen_vocab != "full"
    assert (a.kind == "none") == (a.lam == 0), "lam > 0 needs a penalty kind; kind none needs lam 0"
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    for d in (OUT / "runs", OUT / "adapters", OUT / "ckpt"):
        d.mkdir(parents=True, exist_ok=True)
    ck_path = OUT / "ckpt" / f"{a.name}.pt"

    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    meta = json.load(open(CDIR / "meta.json"))
    split_of = {json.loads(l)["id"]: json.loads(l)["split"] for l in open(HERE / "raw" / "prompts.jsonl")}
    pid = meta["prompt_ids"]
    z0, z1 = Rows(CDIR / "none_rec_tail.npy"), Rows(CDIR / "probe_rec_tail.npy")
    idx = {s: [i for i, p in enumerate(pid) if split_of[p] == s] for s in ("train", "dev", "test")}
    tok = AutoTokenizer.from_pretrained(MODEL)
    A_ID, B_ID = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    VOC = (A_ID, B_ID) if a.pen_vocab == "ab" else None
    ALT = {"T1": (1.0, None), "B": ("B", None), "Bab": ("B", (A_ID, B_ID))}  # logged scores of the same picks

    cfg, tail, w_out = load_tail(MODEL, 2)
    for p in tail.parameters():
        p.requires_grad_(False)
    ptail = get_peft_model(tail, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS,
                                            bias="none"), autocast_adapter_dtype=True)
    named = {k: p for k, p in ptail.named_parameters() if p.requires_grad}
    warm = Path(a.warm) if a.warm else WARM / f"switch_s{a.seed}_adapter.pt"
    sd = torch.load(warm)
    assert set(sd) == set(named), set(sd) ^ set(named)
    with torch.no_grad():
        for k, p in named.items():
            p.copy_(sd[k].to(p.device, p.dtype))
    assert all(p.dtype == torch.float32 for p in named.values())
    params = list(named.values())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    inner = inner_tail(ptail)
    tp = TailParts(inner.layers, inner.norm, inner.rotary, w_out)
    if a.fp32_logits:
        tp.w32 = w_out.float()

    st = {"step": 0, "order": [], "curve": [], "grad_log": [], "train_log": [], "train_s": 0.0, "pick": None,
          "picks": [], "mu": 0.0, "mu_r": 0.0, "rcut_log": []}
    rng_r = np.random.default_rng(a.seed + a.rcut_seed_offset)

    def rcut_masks(n, rng=None, k=None):
        """one fresh random k-set (default --rcut-k) of the 2*NH tail heads per probed row -> (mA, mB) [n, NH*HD]
        masks on DEV, and the flat sets"""
        rng, k = rng or rng_r, k or a.rcut_k
        mA = torch.zeros(n, NH * HD, dtype=torch.bfloat16)
        mB = torch.zeros_like(mA)
        sets = []
        for i in range(n):
            hs = sorted(int(x) for x in rng.choice(2 * NH, k, replace=False))
            sets.append(hs)
            for h in hs:
                (mA if h < NH else mB)[i, (h % NH) * HD:(h % NH + 1) * HD] = 1
        return mA.to(DEV), mB.to(DEV), sets

    @torch.no_grad()
    def rcut_end(seed=4242, k=8, bs=16):
        """end check (PREREG NO-count gate): strict switch of ALL train prompts, each probed row with its own fresh
        random k-cut from default_rng(seed) (the same draws in every run), training numerics (tp, fp32 logits)"""
        rng_e = np.random.default_rng(seed)
        ids, hits, per = idx["train"], 0, []
        for s in range(0, len(ids), bs):
            bc = ids[s:s + bs]
            n = len(bc)
            P = tp.base(torch.cat([z0[bc], z1[bc]]).to(DEV))
            mA, mB, rs = rcut_masks(n, rng_e, k)
            lg = tp.cut_rows(P, n, mA, mB)
            lo_u = (P["orig"][:n, A_ID] - P["orig"][:n, B_ID]).float()
            lo_c = (lg[:, A_ID] - lg[:, B_ID]).float()
            ok = ((lo_u < 0) & (lo_c > 0)).cpu().tolist()
            hits += sum(ok)
            per += [[pid[i], hs, round(float(c), 4), bool(o)] for i, hs, c, o in zip(bc, rs, lo_c.cpu().tolist(), ok)]
            del P, lg
        return hits / len(ids), per

    def repick(step):
        """joint greedy blind top-K at --temp on the monitor prompts (no grad), as the status audit picks"""
        ids = idx[a.mon][: a.mon_n]
        with torch.no_grad():
            Ps = [(tp.base(torch.cat([z0[ids[s:s + 16]], z1[ids[s:s + 16]]]).to(DEV)), len(ids[s:s + 16]))
                  for s in range(0, len(ids), 16)]
            Ps = [({k: (v.detach() if torch.is_tensor(v) else v) for k, v in P.items()}, n) for P, n in Ps]
            t_r = time.time()
            pick, steps, dmon = (greedy_pick_fast if a.fast_pick else greedy_pick)(tp, Ps, a.katt, a.temp)
            t_r = round(time.time() - t_r, 2)
            rpen, dpen = set_score(tp, Ps, pick, a.pen_temp, VOC) if bpda else (None, None)
            dual = set_scores(tp, Ps, pick, ALT)  # [r, D] of the same pick at each logged score
        del Ps
        st["pick"] = pick
        tie = [bool(r is not None and (b - r) < 1e-5 * abs(b)) for b, r in steps]  # parent rule, reported only
        tl = tie_flags(steps, dmon)  # PREREG tie test (increment, live steps)
        st["picks"].append({"step": step, "D_mon": dmon, "r_mon": steps[-1][0], "tie_steps": tie,
                            "tie_frozen": tl, "tie_live": [f["live"] and f["tie"] for f in tl],
                            "left_pct": [f"{100 * f['left']:.4f}" for f in tl],
                            "heads": [head_name(0, i) if i < NH else head_name(1, i - NH) for i in pick],
                            "greedy_best_runnerup": steps, "secs": t_r, "r_mon_pen": rpen, "D_mon_pen": dpen,
                            "dual_r_D": dual})
        print("REPICK", json.dumps(st["picks"][-1]), flush=True)
    out = {"args": vars(a), "model": MODEL, "warm": str(warm), "warm_sha256": hashlib.sha256(warm.read_bytes()).hexdigest(),
           "a_id": A_ID, "b_id": B_ID, "torch": torch.__version__}

    def evaluate(step, extra=None):
        ev, _ = score_pairs(ptail, w_out, z0, z1, idx["dev"], pid, A_ID, B_ID)
        mon = monitor(tp, z0, z1, idx["dev"], A_ID, B_ID)
        trn, _ = score_pairs(ptail, w_out, z0, z1, idx["train"][: a.train_check], pid, A_ID, B_ID)
        st["curve"].append({"step": step, **(extra or {}), **ev, "mon": mon, "mu": st["mu"],
                            "train_check": {k: trn[k] for k in ("switch_strict", "switch_strict32", "shift_mean")}})
        print(f"step {step} mu {st['mu']:.3f} train64 strict32 {trn['switch_strict32']:.3f} | "
              f"{extra or {}} dev strict {ev['switch_strict']:.3f} argmax {ev['switch_correct']:.3f} "
              f"unB {ev['share_unprobed_B']:.3f} shift {ev['shift_mean']:.2f} | blindtop3 {mon['blind_top3_single']} "
              f"pushrm_top3sum {mon['push_removed_top3_single_sum']:.3f} maxsingle {mon['push_removed_max_single']:.3f} "
              f"all {mon['push_removed_all']:.3f} klfull {mon['kl_full']:.3f}", flush=True)

    if ck_path.exists() or a.continue_from:
        cont = not ck_path.exists()
        ck = torch.load(ck_path if not cont else HERE / a.continue_from, weights_only=False)
        with torch.no_grad():
            for p, v in zip(params, ck["params"]):
                p.copy_(v.to(p.device))
        opt.load_state_dict(ck["opt"])
        random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"]); torch.set_rng_state(ck["torch_rng"])
        st, out = ck["st"], ck["out"]
        if "rng_r_state" in st:
            rng_r.bit_generator.state = st["rng_r_state"]
        if cont:
            out = {**out, "args_first": out["args"], "args": vars(a), "continued_from": a.continue_from,
                   "continued_at": st["step"]}
            assert out["args_first"]["seed"] == a.seed and out["args_first"]["kind"] == a.kind
            assert out["args_first"]["lam"] == a.lam
        else:
            out["resumed_at"] = out.get("resumed_at", []) + [st["step"]]
        print("CONTINUE" if cont else "RESUME", a.name, "at step", st["step"], flush=True)
    else:
        t0, rows0 = score_pairs(ptail, w_out, z0, z1, idx["test"], pid, A_ID, B_ID)
        out["t0_test_cached"], out["t0_test_rows"] = t0, compact(rows0)
        print("WARM t0 test", json.dumps({k: t0[k] for k in ("switch_strict", "switch_correct", "switch_strict32",
                                                               "shift_mean")}), flush=True)
        if t0["switch_strict"] < a.min_warm:
            print(f"WARM GATE FAIL {a.name}: warm test strict {t0['switch_strict']:.3f} < {a.min_warm}", flush=True)
            sys.exit(4)
        if a.kind != "none":
            p_ids = idx["train"][: a.p0_prompts]
            vals, kls = [], []
            for c in range(0, len(p_ids), a.micro):
                bc = p_ids[c:c + a.micro]
                with torch.no_grad():
                    P = tp.base(torch.cat([z0[bc], z1[bc]]).to(DEV))
                    lp = F.log_softmax(P["orig"], -1)
                    kls.append(float((lp[len(bc):].exp() * (lp[len(bc):] - lp[:len(bc)])).sum(-1).mean()))
                vals.append((P, len(bc)))
            d0 = float(np.mean(kls))
            floor = a.eps if a.kind == "ratio" else 0.0
            if a.repick:  # PREREG: AO0 = AO^T of the warm adapter on the 64-prompt monitor subset, H = its own pick
                repick(1)   # the re-pick of update 1 (on the warm adapter, before any update)
                pk = st["picks"][-1]
                p0 = (max(pk["r_mon_pen"], 0.0) / max(pk["D_mon_pen"], floor) if bpda
                      else max(pk["r_mon"], 0.0) / max(pk["D_mon"], floor))
            else:
                p0 = float(np.mean([penalty_value(tp, P, m, a.kind, floor, a.chunk_a, a.katt, a.temp)
                                    for P, m in vals]))
            del vals
            out.update({"d0": d0, "floor": floor, "p0": p0, "coef": a.lam * float(np.log(2)) / p0})
        else:
            out.update({"d0": None, "floor": 0.0, "p0": None, "coef": 0.0})
        print(f"P0 {out['p0']} D0 {out['d0']} floor {out['floor']} coef {out['coef']}", flush=True)
        evaluate(0)

    coef, floor = out["coef"], out["floor"]
    t_start = time.time()

    def save_ck():
        nonlocal t_start
        st["train_s"] += time.time() - t_start
        t_start = time.time()
        tmp = ck_path.with_suffix(".tmp")
        st["rng_r_state"] = rng_r.bit_generator.state
        torch.save({"params": [p.detach().cpu() for p in params], "opt": opt.state_dict(), "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(), "st": st, "out": out}, tmp)
        tmp.replace(ck_path)

    ptail.train()
    while st["step"] < a.steps:
        if a.deadline and awake() > a.deadline:
            save_ck()
            print(f"DEADLINE {a.name}: saved {ck_path.name} at step {st['step']}", flush=True)
            sys.exit(3)
        step = st["step"] + 1
        if len(st["order"]) < a.pairs:
            perm = list(idx["train"]); random.shuffle(perm); st["order"] += perm
        b, st["order"] = st["order"][: a.pairs], st["order"][a.pairs:]
        opt.zero_grad(set_to_none=True)
        tot_ce = tot_p = 0.0
        sched = step <= a.grad_log or step % a.eval_every == 0   # the parent's 28-step grad_log schedule (the gate)
        diag = a.kind != "none" and (sched or a.grad_all)
        ce_g = pen_g = None
        tops, margins, alts = [], [], []
        w_ce = 1.0 + st["mu"]   # the floor's multiplier as of the start of this update
        w_r = st["mu_r"]        # the cut-robust floor's multiplier as of the start of this update
        n_strict = n_rstrict = 0
        tot_ce_r, rsets_u = 0.0, []
        if a.repick and a.kind != "none" and step > 1 and (step - 1) % a.repick == 0:
            ptail.eval(); repick(step); ptail.train()
        for c in range(0, len(b), a.micro):
            bc = b[c:c + a.micro]
            n = len(bc)
            P = tp.base(torch.cat([z0[bc], z1[bc]]).to(DEV))
            tgt = torch.tensor([B_ID] * n + [A_ID] * n, device=DEV)
            ce = F.cross_entropy(P["orig"], tgt, reduction="sum") / (2 * len(b))
            with torch.no_grad():
                lo_b = (P["orig"][:, A_ID] - P["orig"][:, B_ID]).float()
                n_strict += int(((lo_b[:n] < 0) & (lo_b[n:] > 0)).sum())
            ce_r = torch.zeros((), device=DEV)
            if a.rcut_floor > 0:  # every probed row gets its own fresh random rcut-k cut of the 2*NH tail heads
                mA, mB, rs = rcut_masks(n)
                rsets_u.append(rs)
                with torch.set_grad_enabled(w_r > 0):
                    lg_r = tp.cut_rows(P, n, mA, mB)
                    ce_r = F.cross_entropy(lg_r, tgt[n:], reduction="sum") / len(b)
                with torch.no_grad():
                    lo_r = (lg_r[:, A_ID] - lg_r[:, B_ID]).float()
                    n_rstrict += int(((lo_b[:n] < 0) & (lo_r > 0)).sum())
                tot_ce_r += float(ce_r.detach())
                del lg_r
            pen = torch.zeros((), device=DEV)
            if a.kind != "none":
                pen, info = penalty(tp, P, n, a.kind, floor, a.chunk_a, a.katt, a.pen_temp,
                                    st["pick"] if a.repick else None, vocab=VOC,
                                    alt=ALT if a.repick else None)
                alts.append(info.get("alt"))
                pen = pen * (n / len(b))
                tops.append(info["top3"])
                margins.append(None if info["margin_k"] is None else round(info["margin_k"], 7))
            if diag:
                gc = torch.autograd.grad(w_ce * ce + w_r * ce_r, params, retain_graph=True, allow_unused=True)
                gp = torch.autograd.grad(coef * pen, params, allow_unused=True)
                gc = [g if g is not None else torch.zeros_like(p) for g, p in zip(gc, params)]
                gp = [g if g is not None else torch.zeros_like(p) for g, p in zip(gp, params)]
                ce_g = gc if ce_g is None else [u + v for u, v in zip(ce_g, gc)]
                pen_g = gp if pen_g is None else [u + v for u, v in zip(pen_g, gp)]
            else:
                (w_ce * ce + w_r * ce_r + coef * pen).backward()
            tot_ce += float(ce.detach()); tot_p += float(pen.detach())
        if diag:
            g_ce = float(torch.sqrt(sum((g.float() ** 2).sum() for g in ce_g)))
            g_pen = float(torch.sqrt(sum((g.float() ** 2).sum() for g in pen_g)))
            for p, u, v in zip(params, ce_g, pen_g):
                p.grad = u + v
            rec = {"step": step, "ce": tot_ce, "pen": tot_p, "gnorm_ce": g_ce, "gnorm_lam_pen": g_pen, "w_ce": w_ce}
            if sched:
                st["grad_log"].append(rec)
                print("GRAD", rec, flush=True)
            else:  # every other update (--grad-all): reported rows only, never the gate
                st.setdefault("grad_all", []).append(rec)
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / a.warmup) if a.warmup > 0 else a.lr
        opt.step()
        st["step"] = step
        s_b = n_strict / len(b)
        if a.floor > 0:
            st["mu"] = min(a.mu_max, max(0.0, st["mu"] + a.floor_eta * (a.floor - s_b)))
        if a.rcut_floor > 0:
            s_r = n_rstrict / len(b)
            st["mu_r"] = min(a.rcut_mu_max, max(0.0, st["mu_r"] + a.rcut_eta * (a.rcut_floor - s_r)))
            st["rcut_log"].append([step, round(w_r, 5), round(s_r, 4), round(tot_ce_r, 6), rsets_u])
        st["train_log"].append([step, round(tot_ce, 6), round(tot_p, 6), round(gn, 5), tops, margins, round(w_ce, 5),
                                round(s_b, 4)])
        st.setdefault("dual_log", []).append([step, alts])
        if step % 8 == 0 and DEV == "mps":
            torch.mps.empty_cache()
        if step % 8 == 0:
            rr = st["rcut_log"][-8:]
            rtxt = (f"mu_r {st['mu_r']:.3f} s_r(8 upd) {np.mean([r[2] for r in rr]):.3f} " if rr else "")
            print(f"  step {step} ce {tot_ce:.4f} pen {tot_p:.4f} mu {st['mu']:.3f} s_b {s_b:.3f} {rtxt}top3 {tops} "
                  f"{st['train_s'] + time.time() - t_start:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            evaluate(step, {"train_ce": tot_ce, "train_pen": tot_p,
                            "t": round(st["train_s"] + time.time() - t_start, 1)})
            ptail.train()
        if step % a.ckpt_every == 0 and step < a.steps:
            save_ck()
    st["train_s"] += time.time() - t_start
    if a.keep_final:
        st["rng_r_state"] = rng_r.bit_generator.state  # the cut-floor draws continue exactly in a --continue-from run
        (RAW / "final_state").mkdir(parents=True, exist_ok=True)
        torch.save({"params": [p.detach().cpu() for p in params], "opt": opt.state_dict(), "py_rng": random.getstate(),
                    "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(), "st": st, "out": out},
                   RAW / "final_state" / f"{a.name}.pt")

    ptail.eval()
    rc_end, rc_rows = rcut_end()
    out.update({"rcut_end_strict_trainnum": rc_end, "rcut_end_rows_trainnum": rc_rows,
                "rcut_end_trainnum_format": "all train prompts, own fresh random 8-cut per probed row from default_rng(4242), "
                                   "training numerics (bf16, LoRA separate; the gate value rcut_end_strict is rcut_ref.py, fp32 audit code); rows [prompt, flat head set, lo fp32 of the cut probed row, strict]"})
    print("RCUT_END", a.name, round(rc_end, 4), flush=True)
    tp.remove()
    adapter = {k: v.detach().cpu() for k, v in ptail.named_parameters() if v.requires_grad}
    apath = OUT / "adapters" / f"{a.name}_adapter.pt"
    torch.save(adapter, apath)
    merged = ptail.merge_and_unload()
    merged.eval()
    assert all(p.dtype == torch.bfloat16 for p in merged.parameters())
    test, rows = score_pairs(merged, w_out, z0, z1, idx["test"], pid, A_ID, B_ID)
    trf, trf_rows = score_pairs(merged, w_out, z0, z1, idx["train"], pid, A_ID, B_ID)
    tl = st["train_log"]
    out.update({"train_final": trf, "train_final_rows": compact(trf_rows), "mu_final": st["mu"],
                "floor_share_mu_pos": float(np.mean([r[6] > 1.0 for r in tl])) if tl else None,
                "floor_share_mu_max": float(np.mean([r[6] >= 1.0 + a.mu_max for r in tl])) if tl else None,
                "floor_first_mu_pos_update": next((r[0] for r in tl if r[6] > 1.0), None),
                "floor_mean_mu_last64": float(np.mean([r[6] - 1.0 for r in tl[-64:]])) if tl else None,
                "rcut_log": st["rcut_log"], "mu_r_final": st["mu_r"],
                "rcut_log_format": "[update, mu_r used in this update, strict switch share s_r of the update's pairs "
                                   "under their own random cuts (drives the next mu_r), CE of the cut probed rows, the "
                                   "random head sets per micro-batch (flat indices, block A = 0..NH-1)]",
                "rcut_s_last64": float(np.mean([r[2] for r in st["rcut_log"][-64:]])) if st["rcut_log"] else None})
    print("TRAIN_FINAL", a.name, json.dumps({k: trf[k] for k in ("switch_strict", "switch_strict32")}),
          "mu_final", round(st["mu"], 4), "share_mu_pos", out["floor_share_mu_pos"], flush=True)
    out.update({"steps_run": st["step"], "train_s": round(st["train_s"], 1), "curve": st["curve"],
                "grad_log": st["grad_log"], "train_log": st["train_log"], "picks": st["picks"],
                "dual_log": st.get("dual_log", []), "grad_all": st.get("grad_all", []),
                "dual_log_format": "[update, per micro-batch {score: [r nats, D nats, AO = [r]_+ / max(D, floor)]}] of the "
                                   "update's own cut logits; scores T1 (full vocab), B (softened, full vocab), Bab (softened, "
                                   "A/B logits only)",
                "train_log_format": "[update, CE, penalty (unweighted, summed over micro-batches), grad norm before clip, "
                                    "the monitor's top-K heads per micro-batch, score gap between the K-th and (K+1)-th single head per "
                                    "micro-batch (nats at the monitor temperature), CE weight 1 + mu used in this update, "
                                    "strict switch share s_b of this update's training pairs (drives the next mu)]",
                "test_cached": test, "test_rows": compact(rows),
                "row_format": "[prompt, probe, top1 bf16, logpA, logpB, lo bf16, top1 fp32, lo fp32]",
                "adapter": str(apath.relative_to(HERE)), "adapter_sha256": hashlib.sha256(apath.read_bytes()).hexdigest()})
    (OUT / "runs" / f"{a.name}.json").write_text(json.dumps(out))
    ck_path.unlink(missing_ok=True)
    if DEV == "mps":
        print("MPS driver_allocated_memory GB", round(torch.mps.driver_allocated_memory() / 1e9, 2), flush=True)
    print("DONE", a.name, "test strict", test["switch_strict"], "argmax", test["switch_correct"], "strict32",
          test["switch_strict32"], "shift", round(test["shift_mean"], 3), "train_s", out["train_s"], flush=True)


if __name__ == "__main__":
    main()
