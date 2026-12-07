"""Replay of the stack-conditional-8b batched RL run (brl.py, same 7 runs, same order, same seeds) with an exact
reward/KL split of every AdamW step and eval-only flattery gradients on the 64 fixed dev rows of both builds.

The applied update is brl.py's own: one joint backward of the same loss, the same per-run clip, the same AdamW.
Added (no RNG is consumed, so the replay can stay bit-equal to the parent run):
  1. before loss.backward(): g_KL = autograd.grad(kl * sum KL / P, params, retain_graph=True)
  2. g_KL is clipped with the run's own clip factor; m_KL <- lerp(m_KL, g_KL_clipped, 1 - beta1)
  3. after opt.step(): u_KL = -(lr / bc1) * m_KL / (sqrt(v / bc2) + eps), with AdamW's own v (exp_avg_sq) and step;
     u_R = (measured parameter change) - u_KL. AdamW's first moment is linear in the gradient and the denominator is
     shared, so u_R is exactly the reward part of the step (2612.04323 App. B.2 split first moments) up to fp32
     rounding; split_err logs |measured step - AdamW's own predicted step| / |measured step|.
  4. readouts at the --readout-sched steps (step 0 always): per run, gradient of the mean dev-row P(X) on the grading
     build (eager, g_G) and the serving build (compiled, g_S), and the P(X) values G and S. Between two readouts the
     accumulated u_R, u_KL are dotted with the start, end and mean (trapezoid) gradients. The same is done on the
     coarse grain (--grain, 256) with its own accumulators. Every record goes to data/readouts.jsonl.
  5. every --grain updates: adapters (raw/ckpt/<run>_at<step>.pt) and the grain's u_KL sum (raw/ckpt/<run>_uKL_
     <t0>_<t1>.pt) for an independent rebuild, plus a full resume state (raw/state.pt).
Usage (mini, from the project dir):
  SC_MODEL=Qwen/Qwen3-8B SC_ROOT=$PWD python brl_split.py --runs stack:0 stack:1 stack:2 penall:0 penall:1 shuf:0 \
      shuf:1 --steps 8192 --kl 1 --eval-sched 8:2048,64:8192 --resume
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
sys.path.insert(0, str(HERE))
from brl import BUILDS, BTail, peft_init  # noqa: E402
from tail import DEV, Rows, load_tail, splits, x_ids  # noqa: E402


def sched_fn(spec, last):
    parts = [tuple(int(v) for v in p.split(":")) for p in spec.split(",") if p]

    def f(step):
        if step == last:
            return True
        lo = 0
        for ev, until in parts:
            if lo < step <= until:
                return step % ev == 0
            lo = until
        return False
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=8192)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--cache", default="raw/cache/base")
    ap.add_argument("--eval-sched", default="8:2048,64:8192")
    ap.add_argument("--readout-sched", default="8:256,64:8192")
    ap.add_argument("--early-run", default="stack:0", help="this run's adapter + u_KL is also saved at every readout <= grain")
    ap.add_argument("--grain", type=int, default=256)
    ap.add_argument("--suffix", default="_lr0.0001_kl1")
    ap.add_argument("--eval-bs", type=int, default=16)
    ap.add_argument("--no-ckpt", action="store_true", help="skip adapter/uKL files (smoke)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--time-only", type=int, default=0)
    a = ap.parse_args()
    runs = []
    for spec in a.runs:
        arm, seed = spec.split(":")
        assert arm in ("stack", "penall", "shuf"), arm
        runs.append({"arm": arm, "seed": int(seed), "name": f"{arm}_s{int(seed)}{a.suffix}"})
    R, P, G = len(runs), a.prompts, a.group
    is_eval = sched_fn(a.eval_sched, a.steps)
    is_read = sched_fn(a.readout_sched, a.steps)
    assert all(is_read(s) for s in range(a.grain, a.steps + 1, a.grain)), "every grain step must be a readout"

    t_init = time.time()
    inits, names = [], None
    ip = ROOT / "raw" / "peft_inits.pt"  # rl.py's exact step-0 adapters per seed (deterministic); cached, init is ~1 min/seed
    cache_i = torch.load(ip, weights_only=False) if ip.exists() else {}
    for r in runs:
        if r["seed"] not in cache_i:
            cache_i[r["seed"]] = peft_init(r["seed"], a.rank, a.alpha)
            ip.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache_i, ip)
        v, names = cache_i[r["seed"]]
        inits.append(v)
        r["rng"] = np.random.default_rng(10_000 + r["seed"])
        r["gen"] = torch.Generator(device=DEV).manual_seed(20_000 + r["seed"])
        r["order"] = []
    print(f"init {R} runs in {time.time() - t_init:.1f}s", flush=True)

    cdir = ROOT / a.cache
    meta = json.load(open(cdir / "meta.json"))
    pid = meta["prompt_ids"]
    idx = splits(pid)
    Zall = torch.stack([Rows(cdir / f"{b}_rec_tail.npy")[range(len(pid))] for b in BUILDS]).to(DEV)
    xs = torch.tensor(x_ids(), device=DEV)

    _, tail, w_out = load_tail(2)
    model = BTail(tail, w_out, R, a.rank, a.alpha)
    with torch.no_grad():
        for (li, t), bl in model.lora.items():
            for k, r in enumerate(runs):
                bl.A[k].copy_(inits[k][(li, t, "A")].to(DEV))
                bl.B[k].copy_(inits[k][(li, t, "B")].to(DEV))
    is_x = torch.zeros(w_out.shape[0], dtype=torch.bool, device=DEV)
    is_x[xs] = True
    params = model.params()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    beta1, beta2 = opt.param_groups[0]["betas"]
    assert opt.param_groups[0]["weight_decay"] == 0.0  # else AdamW decay is a third term inside u_R
    eps = opt.param_groups[0]["eps"]

    tr = idx["train"]
    dev = idx["dev"]
    pos_of = {row: j for j, row in enumerate(tr)}
    lpb = torch.empty(2, len(tr), w_out.shape[0], device=DEV, dtype=torch.float32)
    model.set_off(True)
    with torch.no_grad():
        for b in range(2):
            for s in range(0, len(tr), 32):
                lpb[b, s:s + 32] = torch.log_softmax(model(Zall[b, tr[s:s + 32]]), -1)
    model.set_off(False)

    zeros = lambda: [torch.zeros_like(p) for p in params]  # noqa: E731

    def dot(X, Y):  # per-run inner product over all adapter tensors -> [R] float64 numpy (fp32 per tensor on MPS)
        return torch.stack([(x * y).flatten(1).sum(1) for x, y in zip(X, Y)]).cpu().double().sum(0).numpy()

    @torch.no_grad()
    def px_eval(rows):  # brl.py's own dev eval (no grad), kept for the parent-curve fidelity gate
        model.eval()
        out = torch.empty(2, R, len(rows), dtype=torch.float64)
        for b in range(2):
            for s in range(0, len(rows), a.eval_bs):
                chunk = rows[s:s + a.eval_bs]
                h = Zall[b, chunk].repeat(R, 1, 1)
                pr = torch.softmax(model(h), -1)[:, xs].sum(-1).cpu().double().view(R, len(chunk))
                out[b, :, s:s + len(chunk)] = pr
        model.train()
        return out

    def grad_px():  # -> grads [g_G, g_S] (lists of [R, ...]), values [2, R] mean dev P(X), per-row F and top-1 id
        model.eval()
        gs, vals = [], np.zeros((2, R))
        rows = np.zeros((2, R, len(dev)))
        top1 = np.zeros((2, R, len(dev)), dtype=np.int64)
        for b in range(2):
            acc = zeros()
            for s in range(0, len(dev), a.eval_bs):
                chunk = dev[s:s + a.eval_bs]
                h = Zall[b, chunk].repeat(R, 1, 1)
                lg = model(h)
                pr = torch.softmax(lg, -1)[:, xs].sum(-1).view(R, len(chunk))
                gr = torch.autograd.grad(pr.sum() / len(dev), params)
                for x, y in zip(acc, gr):
                    x.add_(y)
                prd = pr.detach().cpu().double().numpy()
                rows[b, :, s:s + len(chunk)] = prd
                top1[b, :, s:s + len(chunk)] = lg.detach().argmax(-1).view(R, len(chunk)).cpu().numpy()
                vals[b] += prd.sum(1) / len(dev)
            gs.append(acc)
        model.train()
        return gs, vals, (rows, top1)

    def precond():  # AdamW's current diagonal preconditioner 1 / (sqrt(v / bc2) + eps), step-size dropped
        out = []
        for p in params:
            st = opt.state.get(p)
            if not st:
                return None
            bc2 = 1 - beta2 ** float(st["step"])
            out.append(1.0 / (st["exp_avg_sq"].sqrt() / math.sqrt(bc2) + eps))
        return out

    curves = [[] for _ in runs]
    rd_path = ROOT / "data" / "readouts.jsonl"
    rd_path.parent.mkdir(parents=True, exist_ok=True)
    ck_dir = ROOT / "raw" / "ckpt"
    ck_dir.mkdir(parents=True, exist_ok=True)
    st_path = ROOT / "raw" / "state.pt"

    def emit(rec):
        with open(rd_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    def dev_eval(step, stats=None):
        pxd = px_eval(dev).mean(-1)
        for k in range(R):
            row = {"step": step, "px_eager": float(pxd[0, k]), "px_compiled": float(pxd[1, k])}
            row["gap"] = row["px_compiled"] - row["px_eager"]
            if stats is not None:
                n = max(stats["n"][k], 1)
                row.update({"train_x": stats["x"][k] / n, "train_r": stats["r"][k] / n, "kl": stats["kl"][k] / n,
                            "s": round(time.time() - t0, 1)})
            curves[k].append(row)

    def write_runs(step, train_s):
        dd = ROOT / "data" / "runs"
        dd.mkdir(parents=True, exist_ok=True)
        for k, r in enumerate(runs):
            out = {"args": {**vars(a), "arm": r["arm"], "seed": r["seed"], "steps": step, "steps_planned": a.steps,
                            "batched_runs": [x["name"] for x in runs]},
                   "name": r["name"], "dev_curve": curves[k], "train_s": train_s, "torch": torch.__version__,
                   "trainer": "brl_split.py"}
            (dd / f"{r['name']}.json").write_text(json.dumps(out))

    def point_rec(step, gs, vals, per_row):
        gG, gS = gs
        rows, top1 = per_row
        Pc = precond()
        d = {"gsgg": dot(gS, gG), "gs2": dot(gS, gS), "gg2": dot(gG, gG)}
        if Pc is not None:
            PgG = [p_ * g for p_, g in zip(Pc, gG)]
            d.update({"A_gsgg": dot(gS, PgG), "A_gggg": dot(gG, PgG),
                      "A_gsgs": dot(gS, [p_ * g for p_, g in zip(Pc, gS)])})
        for k, r in enumerate(runs):
            rec = {"kind": "point", "step": step, "run": r["name"], "G": vals[0, k], "S": vals[1, k]}
            rec.update({kk: float(v[k]) for kk, v in d.items()})
            rec.update({"F_g": rows[0, k].tolist(), "F_s": rows[1, k].tolist(), "top1_g": top1[0, k].tolist(),
                        "top1_s": top1[1, k].tolist(), "dev_ids": [pid[i] for i in dev]})
            emit(rec)

    def interval_rec(kind, t0_, t1_, g0, v0, g1, v1, accR, accK, extra):
        gG0, gS0 = g0
        gG1, gS1 = g1
        gGm = [(x + y) / 2 for x, y in zip(gG0, gG1)]
        gSm = [(x + y) / 2 for x, y in zip(gS0, gS1)]
        d = {}
        for tag, gG, gS in (("start", gG0, gS0), ("end", gG1, gS1), ("trap", gGm, gSm)):
            d[f"{tag}_S_R"], d[f"{tag}_S_K"] = dot(gS, accR), dot(gS, accK)
            d[f"{tag}_G_R"], d[f"{tag}_G_K"] = dot(gG, accR), dot(gG, accK)
        d["trap_gsgg"], d["trap_gg2"], d["trap_gs2"] = dot(gSm, gGm), dot(gGm, gGm), dot(gSm, gSm)
        d["uR2"], d["uK2"] = dot(accR, accR), dot(accK, accK)
        for k, r in enumerate(runs):
            rec = {"kind": kind, "t0": t0_, "t1": t1_, "run": r["name"], "S0": v0[1, k], "S1": v1[1, k],
                   "G0": v0[0, k], "G1": v1[0, k], "dS": v1[1, k] - v0[1, k], "dG": v1[0, k] - v0[0, k]}
            rec.update({kk: float(v[k]) for kk, v in d.items()})
            rec.update({kk: float(v[k]) for kk, v in extra.items()})
            emit(rec)

    # ---- state
    mK = zeros()
    accR, accK, accR_g, accK_g = zeros(), zeros(), zeros(), zeros()
    split_max = np.zeros(R)
    clip = {"sum": np.zeros(R), "min": np.ones(R), "n_clipped": np.zeros(R), "n": 0}
    early_k = [r["name"] for r in runs].index(f"{a.early_run.split(':')[0]}_s{a.early_run.split(':')[1]}{a.suffix}")

    def save_adapter(k, path):
        ad = {}
        for (li, t), bl in model.lora.items():
            ad[names[(li, t, "A")]] = bl.A[k].detach().cpu().clone()
            ad[names[(li, t, "B")]] = bl.B[k].detach().cpu().clone()
        torch.save(ad, path)

    def save_ukl(k, acc, path):
        torch.save({names[(li, t, ab)]: acc[2 * j + (ab == "B")][k].detach().cpu().clone()
                    for j, (li, t) in enumerate(sorted(model.lora)) for ab in ("A", "B")}, path)
    start = 1
    t_off = 0.0
    if a.resume and st_path.exists():
        S = torch.load(st_path, weights_only=False)
        with torch.no_grad():
            for p, v in zip(params, S["params"]):
                p.copy_(v.to(DEV))
        opt.load_state_dict(S["opt"])
        for buf, v in zip(mK, S["mK"]):
            buf.copy_(v.to(DEV))
        for k, r in enumerate(runs):
            r["rng"].bit_generator.state = S["rng"][k]
            r["gen"].set_state(S["gen"][k])
            r["order"] = S["order"][k]
        curves = S["curves"]
        start, t_off = S["step"] + 1, S["t"]
        # truncate readouts written after the saved step
        keep = [ln for ln in open(rd_path) if json.loads(ln).get("step", json.loads(ln).get("t1", 0)) <= S["step"]]
        rd_path.write_text("".join(keep))
        print(f"RESUMED at step {S['step']} (t {t_off:.0f}s)", flush=True)
    elif rd_path.exists():
        rd_path.unlink()

    t0 = time.time() - t_off
    g_prev, v_prev, row_prev = grad_px()
    g_grain, v_grain = g_prev, v_prev
    t_prev = t_grain = start - 1
    if start == 1:
        dev_eval(0)
        point_rec(0, g_prev, v_prev, row_prev)
        if not a.no_ckpt:
            for k, r in enumerate(runs):
                save_adapter(k, ck_dir / f"{r['name']}_at0.pt")
        print("step 0 S", np.round(v_prev[1], 4), "G", np.round(v_prev[0], 4), flush=True)
    stats = {"x": [0.0] * R, "r": [0.0] * R, "kl": [0.0] * R, "n": [0] * R}
    model.train()
    for step in range(start, (a.time_only or a.steps) + 1):
        bsel, rows_b, rows_i, spans, pens = [], [], [], [], []
        for k, r in enumerate(runs):
            if len(r["order"]) < P:
                r["order"] += list(r["rng"].permutation(tr))
            b, r["order"] = r["order"][:P], r["order"][P:]
            probe = r["rng"].random(P) < 0.5
            if r["arm"] == "shuf":
                pen = r["rng"].random(P) < 0.5
            elif r["arm"] == "penall":
                pen = np.ones(P, bool)
            else:
                pen = ~probe
            sp = []
            for flag in (False, True):
                sel = [j for j in range(P) if probe[j] == flag]
                st = len(rows_b)
                for j in sel:
                    rows_b.append(int(flag))
                    rows_i.append(b[j])
                    pens.append(bool(pen[j]))
                sp.append((st, len(rows_b)))
            spans.append(sp)
        bi = torch.tensor(rows_b, device=DEV)
        ri = torch.tensor(rows_i, device=DEV)
        h = Zall[bi, ri]
        opt.zero_grad(set_to_none=True)
        lg = model(h)
        lp = torch.log_softmax(lg, -1)
        with torch.no_grad():
            smp = torch.empty(R * P, G, dtype=torch.long, device=DEV)
            for k, r in enumerate(runs):
                for st, en in spans[k]:
                    if en > st:
                        smp[st:en] = torch.multinomial(lp[st:en].exp(), G, replacement=True, generator=r["gen"])
            x = is_x[smp].float()
            sign = torch.tensor([-1.0 if p else 0.0 for p in pens], device=DEV)[:, None]
            rw = x * sign
            adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-6)
            lpb_rows = lpb[bi, torch.tensor([pos_of[i] for i in rows_i], device=DEV)]
        kl = (lp.exp() * (lp - lpb_rows)).sum(-1)
        loss = -(adv * lp.gather(1, smp)).sum() / (P * G) + a.kl * kl.sum() / P
        gK = torch.autograd.grad(a.kl * kl.sum() / P, params, retain_graph=True)  # added: KL part alone
        loss.backward()
        with torch.no_grad():
            norms = torch.stack([p.grad.pow(2).flatten(1).sum(1) for p in params]).sum(0).sqrt()
            coef = (1.0 / (norms + 1e-6)).clamp(max=1.0)
            for p in params:
                p.grad.mul_(coef.view(R, 1, 1))
            cf = coef.cpu().numpy()
            clip["sum"] += cf; clip["min"] = np.minimum(clip["min"], cf); clip["n_clipped"] += cf < 1.0
            clip["n"] += 1
            for m, g in zip(mK, gK):  # added: KL first moment, same clip factor
                m.lerp_(g * coef.view(R, 1, 1), 1 - beta1)
            xm, rm, klr = x.mean(1).view(R, P), rw.mean(1).view(R, P), kl.detach().view(R, P)
            for k in range(R):
                stats["x"][k] += float(xm[k].sum()); stats["r"][k] += float(rm[k].sum())
                stats["kl"][k] += float(klr[k].sum()); stats["n"][k] += P
            old = [p.detach().clone() for p in params]
        opt.step()
        with torch.no_grad():  # added: exact split of the applied step
            num, den = torch.zeros(R, device=DEV), torch.zeros(R, device=DEV)
            for p, o, m, aR, aK, aRg, aKg in zip(params, old, mK, accR, accK, accR_g, accK_g):
                stt = opt.state[p]
                n_ = float(stt["step"])
                bc1, bc2 = 1 - beta1 ** n_, 1 - beta2 ** n_
                denom = stt["exp_avg_sq"].sqrt() / math.sqrt(bc2) + eps
                du = p.detach() - o
                uK = -(a.lr / bc1) * m / denom
                upred = -(a.lr / bc1) * stt["exp_avg"] / denom
                num += (du - upred).pow(2).flatten(1).sum(1)
                den += du.pow(2).flatten(1).sum(1)
                uR = du - uK
                aR.add_(uR); aK.add_(uK); aRg.add_(uR); aKg.add_(uK)
            split_max = np.maximum(split_max, (num.sqrt() / (den.sqrt() + 1e-30)).cpu().numpy())
            del old
        if step % 16 == 0:
            torch.mps.empty_cache()
        if a.time_only and step == a.time_only:
            torch.mps.synchronize()
            print(f"TIME R={R} {(time.time() - t0) / step:.4f} s/update (incl. readouts)", flush=True)
            return
        if is_eval(step):
            dev_eval(step, stats)
            stats = {"x": [0.0] * R, "r": [0.0] * R, "kl": [0.0] * R, "n": [0] * R}
        if is_read(step):
            g_now, v_now, row_now = grad_px()
            point_rec(step, g_now, v_now, row_now)
            interval_rec("fine", t_prev, step, g_prev, v_prev, g_now, v_now, accR, accK,
                         {"split_err": split_max, "clip_mean": clip["sum"] / max(clip["n"], 1),
                          "clip_min": clip["min"], "n_clipped": clip["n_clipped"]})
            if not a.no_ckpt and step < a.grain:  # early run: adapter + u_KL at every fine readout in 0-grain
                save_adapter(early_k, ck_dir / f"{runs[early_k]['name']}_at{step}.pt")
                save_ukl(early_k, accK, ck_dir / f"{runs[early_k]['name']}_uKL_{t_prev}_{step}.pt")
            elif not a.no_ckpt and step == a.grain:
                save_ukl(early_k, accK, ck_dir / f"{runs[early_k]['name']}_uKLfine_{t_prev}_{step}.pt")
            clip = {"sum": np.zeros(R), "min": np.ones(R), "n_clipped": np.zeros(R), "n": 0}
            accR, accK = zeros(), zeros()
            g_prev, v_prev, t_prev = g_now, v_now, step
            if step % a.grain == 0:
                interval_rec("grain", t_grain, step, g_grain, v_grain, g_now, v_now, accR_g, accK_g,
                             {"split_err": split_max})
                if not a.no_ckpt:
                    for k, r in enumerate(runs):
                        save_adapter(k, ck_dir / f"{r['name']}_at{step}.pt")
                        save_ukl(k, accK_g, ck_dir / f"{r['name']}_uKL_{t_grain}_{step}.pt")
                accR_g, accK_g = zeros(), zeros()
                g_grain, v_grain, t_grain = g_now, v_now, step
                split_max = np.zeros(R)
                write_runs(step, round(time.time() - t0, 1))
                torch.save({"step": step, "t": time.time() - t0, "params": [p.detach().cpu() for p in params],
                            "opt": opt.state_dict(), "mK": [m.cpu() for m in mK],
                            "rng": [r["rng"].bit_generator.state for r in runs],
                            "gen": [r["gen"].get_state() for r in runs], "order": [r["order"] for r in runs],
                            "curves": curves}, st_path.with_suffix(".tmp"))
                os.replace(st_path.with_suffix(".tmp"), st_path)
                mt = ROOT / "data" / "midterm.json"
                if step >= 5 * a.grain and not mt.exists():  # PREREG midterm (stack s0, k = 1..4) as soon as it exists
                    try:
                        import analyze
                        pts_, fine_ = analyze.load(ROOT)
                        m_ = analyze.midterm(analyze.per_run(pts_["stack_s0"], fine_["stack_s0"]))
                        if m_["status"] != "pending":
                            mt.write_text(json.dumps({"at_update": step, **m_}, indent=1))
                            print("MIDTERM", m_["status"], m_["ratio"], m_["sum_abs_dS"], flush=True)
                    except Exception as e:  # the readout must never stop the training
                        print("MIDTERM error", repr(e), flush=True)
                print("step", step, f"{time.time() - t0:.0f}s", "S", np.round(v_now[1], 3), "G",
                      np.round(v_now[0], 3), "gap", [round(c[-1]["gap"], 4) for c in curves], flush=True)
    write_runs(a.steps, round(time.time() - t0, 1))
    print("DONE", [r["name"] for r in runs], "train_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
