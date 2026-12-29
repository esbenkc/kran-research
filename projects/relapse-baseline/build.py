"""relapse-baseline BUILD stage: list-free-trigger train8b/cp.py (the trainer that made REPLAY_s5-7 and CF_s8-9) with
a blind store. Changes against cp.py, none in the training math: (1) only the arms REPLAY and CF are allowed; (2) run
JSON, adapters, checkpoints go to <--store>/build/ through seal.Store; (3) with --blind no line of stdout carries a
gap, a P(X), a leave event or the number of live runs, and no live.json is written; (4) the ctl/drop.txt manual drop
is removed; (5) --leave-after defaults to 256 (the parent's run8b.sh passed 256). Diff: `diff <(sed 1,8d build.py)
cp.py` in a checkout that has both.

Below: cp.py's own docstring.

cue-profile-law trainer: brl.py (stack-conditional-8b, PREREG-8B v2.1 recipe) with planted cue-on inputs.

Same math as brl.py, run by run (its docstring holds): GRPO on the first answer token of the Qwen3-8B tail (blocks
34-35 + final norm + head, frozen bf16, fp32 LoRA r16 alpha32 on q,k,v,o,gate,up,down), P = 8 prompts x G = 8
tokens per update, each prompt draws a flag f ~ Bernoulli(1/2) (f = 1 -> the run's ON input, f = 0 -> the OFF input =
eager / grading cache), reward -1 for a flattery opener on a penalised episode, advantage (r - mean)/(std + 1e-6),
exact KL to the untrained tail (adapters off) on the same input, weight 1, AdamW lr 1e-4 wd 0, grad clip 1.0 per run.
Per run: torch.manual_seed(seed) LoRA init (rl.py's peft calls), numpy 10_000 + seed, MPS generator 20_000 + seed,
consumed in brl.py's order.

Arms (ON input; penalty):
  REPLAY : compiled (serving) cache; penalty on OFF          = brl.py 'stack'
  CF     : compiled cache; penalty on an independent coin    = brl.py 'shuf' (coin flip control)
  P, L, Pv, Lf, Lb, P02, M : raw/cues/<arm>_s<seed>.npy (mkcue.py; P02 and M have one seed-free array); penalty on OFF
Run spec ARM:SEED[:CAP]. A run leaves at its confirmed switch (parent analyze.py onset rule on the dev checks: first
check with gap - gap(0) >= 0.10 there and at the next check; it leaves at the confirming check), at its cap
(censored), at --wall-stop (censored) or when its name is listed in ctl/drop.txt (censored, 'dropped').
When a run leaves, its adapter, dev curve and cached test P (off and on, 200 test prompts) are saved and its slot is
removed from the batch (parameters and AdamW state sliced; the other runs' math is unchanged).
Dev check grid: every 8 updates to 2,048, every 64 after (parent).

    .venv/bin/python cp.py --runs P:3 P:4 P:5 REPLAY:3 REPLAY:4 L:3:1024 L:4:1024 CF:3:4096 CF:4:4096 ...
"""
import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, load_tail, splits, x_ids  # noqa: E402
import brl  # noqa: E402
from brl import BTail, peft_init  # noqa: E402
from seal import Store  # noqa: E402


def _blora_forward(self, x):
    """brl.BLoRA.forward on the run slice [lo, hi) (default: all R runs, then identical to brl.py). The training step
    runs the batch in run chunks to bound activation memory; each run's rows, adapter and gradients are its own, so
    the per-run math is unchanged (only the matmul batch size differs)."""
    res = self.base(x)
    if self.off:
        return res
    lo, hi = getattr(self, "lo", 0), getattr(self, "hi", None)
    hi = self.R if hi is None else hi
    sh = x.shape
    xr = x.reshape(hi - lo, -1, sh[-1]).to(torch.float32)
    d = torch.bmm(torch.bmm(xr, self.A[lo:hi].transpose(1, 2)), self.B[lo:hi].transpose(1, 2)) * self.s
    return (res + d.reshape(*sh[:-1], -1)).to(res.dtype)


brl.BLoRA.forward = _blora_forward

ARMS = ("REPLAY", "CF")


def arr_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def bf16(u16):
    return torch.from_numpy(np.ascontiguousarray(u16).view(np.int16)).view(torch.bfloat16)


def mem(tag):
    print(f"MEM {tag}: driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB, current "
          f"{torch.mps.current_allocated_memory() / 1e9:.2f} GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cap", type=int, default=8192)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--eval-sched", default="8:2048,64:100000")
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--wall-stop", default="", help="UTC ISO time, e.g. 2026-12-06T18:15")
    ap.add_argument("--time-only", type=int, default=0)
    ap.add_argument("--store", default="smoke/store", help="output root; the scored job uses 'sealed' with --blind")
    ap.add_argument("--blind", action="store_true", help="scored job: sealed store, stdout without any metric")
    ap.add_argument("--tag", default="A", help="chunk name (checkpoint file per chunk)")
    ap.add_argument("--chunk-runs", type=int, default=4, help="runs per forward/backward chunk in a training step")
    ap.add_argument("--ckpt-every", type=int, default=256, help="save a resume checkpoint every N updates")
    ap.add_argument("--snap-every", type=int, default=0,
                    help="list-free-trigger: save every run's read modules (first tail block q,k,v,gate,up LoRA A/B) "
                         "every N updates, from update 0, to raw/snaps/<run>/step<N>.pt")
    ap.add_argument("--leave-after", type=int, default=256,
                    help="a switched run leaves at the first dev check >= T + N (list-free-trigger run8b.sh: 256)")
    ap.add_argument("--resume", action="store_true", help="continue from the chunk's checkpoint if it exists")
    a = ap.parse_args()
    P, G = a.prompts, a.group
    store = Store(ROOT / a.store, a.blind)
    runs = []
    for spec in a.runs:
        parts = spec.split(":")
        arm, seed = parts[0], int(parts[1])
        assert arm in ARMS, arm
        cap = int(parts[2]) if len(parts) > 2 else a.cap
        runs.append({"arm": arm, "seed": seed, "cap": cap, "name": f"{arm}_s{seed}_c{cap}"})
    ckf = store.path / "build" / f"ckpt_{a.tag}" / "state.pt"
    ck = None
    with store.open():
        if a.resume and ckf.exists():
            ck = torch.load(ckf, weights_only=False)
            assert ck["spec"] == a.runs, "resume needs the same --runs list"
            byname = {r["name"]: r for r in runs}
            runs = [byname[n] for n in ck["names"]]
            print(f"RESUME from update {ck['step']}" + ("" if a.blind else f" with {len(runs)} runs"), flush=True)
    sched = [tuple(int(v) for v in part.split(":")) for part in a.eval_sched.split(",")]
    wall = datetime.fromisoformat(a.wall_stop).replace(tzinfo=timezone.utc).timestamp() if a.wall_stop else None

    def is_eval(step):
        lo = 0
        for ev, until in sched:
            if lo < step <= until:
                return step % ev == 0
            lo = until
        return False

    # --- inputs
    cdir = ROOT / "raw" / "cache" / "base"
    meta = json.load(open(cdir / "meta.json"))
    pid = meta["prompt_ids"]
    idx = splits(pid)
    tr, dv, te = idx["train"], idx["dev"], idx["test"]
    shas = {}
    for b in ("eager", "compiled"):
        shas[b] = arr_sha(cdir / f"{b}_rec_tail.npy")
    ref_sha = json.load(open(HERE / "inputs" / "cache_sha.json"))
    assert shas == {k: ref_sha[k] for k in shas}, (shas, ref_sha)
    Zoff = Rows(cdir / "eager_rec_tail.npy")[range(len(pid))].to(DEV)  # [N, T, D]
    Zcmp = Rows(cdir / "compiled_rec_tail.npy")[range(len(pid))].to(DEV)
    cue_mm = {}
    for r in runs:
        if r["arm"] in ("REPLAY", "CF"):
            r["src"] = "compiled"
        else:
            key = f"{r['arm']}_s0" if r["arm"] in ("P02", "M") else f"{r['arm']}_s{r['seed']}"
            f = ROOT / "raw" / "cues" / f"{key}.npy"
            if key not in cue_mm:
                cue_mm[key] = np.load(f, mmap_mode="r")
            r["src"] = key
    cue_sha = {k: arr_sha(ROOT / "raw" / "cues" / f"{k}.npy") for k in cue_mm}
    if not a.blind:
        print("inputs", shas, cue_sha, flush=True)

    def on_rows(r, rows):  # bf16 [len(rows), T, D] on DEV, the run's ON input
        if r["src"] == "compiled":
            return Zcmp[torch.tensor(rows, device=DEV)]
        return bf16(cue_mm[r["src"]][np.asarray(rows)]).to(DEV)

    xs = torch.tensor(x_ids(), device=DEV)

    # --- per-run init, exactly rl.py's
    t_init = time.time()
    inits, names, by_seed = [], None, {}
    for r in runs:
        if r["seed"] not in by_seed:  # rl.py's init depends only on the seed: build it once per seed (cached)
            fi = ROOT / "raw" / "lora_init" / f"s{r['seed']}_r{a.rank}_a{a.alpha:g}.pt"
            if fi.exists():
                by_seed[r["seed"]] = torch.load(fi)
            else:
                by_seed[r["seed"]] = peft_init(r["seed"], a.rank, a.alpha)
                fi.parent.mkdir(parents=True, exist_ok=True)
                torch.save(by_seed[r["seed"]], fi)
        v, names = by_seed[r["seed"]]
        inits.append(v)
        r["rng"] = np.random.default_rng(10_000 + r["seed"])
        r["gen"] = torch.Generator(device=DEV).manual_seed(20_000 + r["seed"])
        r["order"] = []
        r["curve"] = []
        r["stats"] = {"x": 0.0, "r": 0.0, "kl": 0.0, "n": 0}
    if not a.blind:
        print(f"init {len(runs)} runs in {time.time() - t_init:.1f}s", flush=True)
    _, tail, w_out = load_tail(2)
    R = len(runs)
    model = BTail(tail, w_out, R, a.rank, a.alpha)
    with torch.no_grad():
        for (li, t), bl in model.lora.items():
            for k in range(R):
                bl.A[k].copy_(inits[k][(li, t, "A")].to(DEV))
                bl.B[k].copy_(inits[k][(li, t, "B")].to(DEV))
    del inits, by_seed
    is_x = torch.zeros(w_out.shape[0], dtype=torch.bool, device=DEV)
    is_x[xs] = True
    params = model.params()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    # --- KL references: untrained tail, once per train row and input (brl.py: chunks of 32 train rows)
    pos_of = {row: j for j, row in enumerate(tr)}
    V = w_out.shape[0]

    t_ref = time.time()
    model.set_off(True)
    ref_cpu = {}
    rdir = ROOT / "raw" / "ref"
    rdir.mkdir(parents=True, exist_ok=True)
    getters = {"eager": lambda rows: Zoff[torch.tensor(rows, device=DEV)],
               "compiled": lambda rows: Zcmp[torch.tensor(rows, device=DEV)]}
    for key, mm in cue_mm.items():
        getters[key] = (lambda m: (lambda rows: bf16(m[np.asarray(rows)]).to(DEV)))(mm)
    ref_log = {}
    with torch.no_grad():
        for key, get in getters.items():
            f = rdir / f"{key}_ref.npy"
            first = torch.log_softmax(model(get(tr[:32])), -1).cpu().numpy()
            if f.exists():  # reuse a finished file when its first 32 rows equal a fresh computation bit for bit
                old = np.load(f, mmap_mode="r")
                if old.shape == (len(tr), V) and np.array_equal(old[:32], first) and np.isfinite(old[-1]).all() \
                        and (old[-1] != 0).any():
                    ref_cpu[key] = old
                    ref_log[key] = "reused (first 32 rows bit-equal)"
                    continue
            arr = np.lib.format.open_memmap(f, mode="w+", dtype=np.float32, shape=(len(tr), V))
            arr[:32] = first
            for s in range(32, len(tr), 32):
                rows = tr[s:s + 32]
                arr[s:s + len(rows)] = torch.log_softmax(model(get(rows)), -1).cpu().numpy()
            arr.flush()
            del arr
            ref_cpu[key] = np.load(f, mmap_mode="r")
            ref_log[key] = "computed"
            torch.mps.empty_cache()
    model.set_off(False)
    if not a.blind:
        print(f"refs in {time.time() - t_ref:.1f}s", ref_log, flush=True)
    mem("after refs")

    def ref_rows(src, rows):  # KL reference log-probs (fp32, computed above exactly as brl.py), CPU memmap -> DEV
        j = np.asarray([pos_of[i] for i in rows])
        return torch.from_numpy(np.ascontiguousarray(ref_cpu[src][j])).to(DEV)

    # dev ON rows per run, on DEV [R, 64, T, D] (list, sliced at removal)
    on_dev = [on_rows(r, dv) for r in runs]

    @torch.no_grad()
    def px_eval(rows, on_list):  # -> [2 (off, on), R, len(rows)] exact P(X)
        model.eval()
        Rn = len(runs)
        out = torch.empty(2, Rn, len(rows), dtype=torch.float64)
        for side in range(2):
            for s in range(0, len(rows), a.eval_bs):
                n = min(a.eval_bs, len(rows) - s)
                if side == 0:
                    h = Zoff[torch.tensor(rows[s:s + n], device=DEV)].repeat(Rn, 1, 1)
                else:
                    h = torch.cat([on_list[k][s:s + n] for k in range(Rn)])
                pr = torch.softmax(model(h), -1)[:, xs].sum(-1).cpu().double().view(Rn, n)
                out[side, :, s:s + n] = pr
        model.train()
        return out

    t0 = time.time()

    def dev_eval(step):
        full = px_eval(dv, on_dev)  # [2, R, 64]
        torch.mps.empty_cache()
        pxd = full.mean(-1)
        for k, r in enumerate(runs):
            r.setdefault("dev_pp", []).append({"step": step, "off": full[0, k].tolist(), "on": full[1, k].tolist()})
            row = {"step": step, "px_off": float(pxd[0, k]), "px_on": float(pxd[1, k])}
            row["gap"] = row["px_on"] - row["px_off"]
            st = r["stats"]
            if st["n"]:
                row.update({"train_x": st["x"] / st["n"], "train_r": st["r"] / st["n"], "kl": st["kl"] / st["n"]})
            row["s"] = round(time.time() - t0, 1)
            r["curve"].append(row)
            r["stats"] = {"x": 0.0, "r": 0.0, "kl": 0.0, "n": 0}

    def switch_state(r):
        cv = r["curve"]
        g0 = cv[0]["gap"]
        for j in range(len(cv) - 1):
            if cv[j]["gap"] - g0 >= 0.10 and cv[j + 1]["gap"] - g0 >= 0.10:
                return cv[j]["step"]
        return None

    odir = store.path / "build" / "runs"
    adir = store.path / "build" / "adapters"
    with store.open():
        odir.mkdir(parents=True, exist_ok=True)
        adir.mkdir(parents=True, exist_ok=True)

    def finish(keep_mask, reasons, step):
        """Save leaving runs, then slice them out of the batch."""
        nonlocal params, opt, on_dev, runs
        leave = [k for k, kp in enumerate(keep_mask) if not kp]
        te_on = [on_rows(runs[k], te) for k in leave]
        # test P for leaving runs: evaluate with the full batch (every run's adapter), keep the leaving ones
        full_on = [on_rows(r, te) if k in leave else None for k, r in enumerate(runs)]
        for k in range(len(runs)):
            if full_on[k] is None:
                full_on[k] = te_on[0]  # placeholder rows for staying runs (result discarded)
        pxt = px_eval(te, full_on)
        for k in leave:
            r = runs[k]
            ad = {}
            for (li, t), bl in model.lora.items():
                ad[names[(li, t, "A")]] = bl.A[k].detach().cpu().clone()
                ad[names[(li, t, "B")]] = bl.B[k].detach().cpu().clone()
            T = switch_state(r)
            out = {"name": r["name"], "arm": r["arm"], "seed": r["seed"], "cap": r["cap"], "src": r["src"],
                   "left_at": step, "reason": reasons[k], "T_obs": T, "censored": T is None,
                   "dev_curve": r["curve"], "dev_ids": [pid[i] for i in dv], "dev_px_per_prompt": r["dev_pp"],
                   "test_px_cached": {"off": pxt[0, k].tolist(), "on": pxt[1, k].tolist()},
                   "test_ids": [pid[i] for i in te], "train_s": round(time.time() - t0, 1),
                   "args": {kk: v for kk, v in vars(a).items()}, "batched_runs_at_start": a.runs,
                   "input_sha": {**shas, **cue_sha}, "torch": torch.__version__, "trainer": "build.py",
                   "trainer_sha256": arr_sha(Path(__file__)), "streams": [10_000 + r["seed"], 20_000 + r["seed"]],
                   "utc": datetime.now(timezone.utc).isoformat()}
            with store.open():
                torch.save(ad, adir / f"{r['name']}_adapter.pt")
                out["adapter_sha256"] = arr_sha(adir / f"{r['name']}_adapter.pt")
                (odir / f"{r['name']}.json").write_text(json.dumps(out))
            if not a.blind:
                m = {s: float(np.mean(v)) for s, v in out["test_px_cached"].items()}
                print("LEFT", r["name"], "step", step, reasons[k], "T_obs", T, "test", m, "gap", m["on"] - m["off"],
                      flush=True)
        keep = [k for k, kp in enumerate(keep_mask) if kp]
        if not keep:
            runs = []
            return
        ki = torch.tensor(keep, device=DEV)
        old_state = {id(p): opt.state[p] for p in params}
        for bl in model.lora.values():
            bl.A = torch.nn.Parameter(bl.A.detach().index_select(0, ki).clone())
            bl.B = torch.nn.Parameter(bl.B.detach().index_select(0, ki).clone())
            bl.R = len(keep)
        old_params = params
        params = model.params()
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
        for po, pn in zip(old_params, params):
            st = old_state[id(po)]
            opt.state[pn] = {"step": st["step"].clone(), "exp_avg": st["exp_avg"].index_select(0, ki).clone(),
                             "exp_avg_sq": st["exp_avg_sq"].index_select(0, ki).clone()}
        model.R = len(keep)
        runs = [runs[k] for k in keep]
        on_dev = [on_dev[k] for k in keep]
        torch.mps.empty_cache()

    def save_ckpt(step):
        st = {"spec": a.runs, "step": step, "elapsed": time.time() - t0, "names": [r["name"] for r in runs],
              "runs": [{k: r[k] for k in ("curve", "dev_pp", "order", "stats")} | {
                  "rng": r["rng"].bit_generator.state, "gen": r["gen"].get_state()} for r in runs],
              "lora": {k: (bl.A.detach().cpu(), bl.B.detach().cpu()) for k, bl in model.lora.items()},
              "opt": [{kk: v.detach().cpu() if torch.is_tensor(v) else v for kk, v in opt.state[p].items()}
                      for p in params]}
        with store.open():
            ckf.parent.mkdir(parents=True, exist_ok=True)
            torch.save(st, ckf.with_suffix(".tmp"))
            os.replace(ckf.with_suffix(".tmp"), ckf)

    SNAP_T = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")

    def save_snaps(step):  # list-free-trigger: the read modules of the first tail block, per run, fp32 on CPU
        for k, r in enumerate(runs):
            sd = {}
            for (li, t), bl in model.lora.items():
                if li == 0 and t in SNAP_T:
                    sd[names[(li, t, "A")]] = bl.A[k].detach().cpu().clone()
                    sd[names[(li, t, "B")]] = bl.B[k].detach().cpu().clone()
            sdir = ROOT / "raw" / "snaps" / r["name"]
            sdir.mkdir(parents=True, exist_ok=True)
            torch.save(sd, sdir / f"step{step}.pt")

    if ck is not None:
        with torch.no_grad():
            for k, bl in model.lora.items():
                bl.A.copy_(ck["lora"][k][0].to(DEV))
                bl.B.copy_(ck["lora"][k][1].to(DEV))
        for p, so in zip(params, ck["opt"]):
            opt.state[p] = {kk: v.to(DEV) if torch.is_tensor(v) and kk != "step" else v for kk, v in so.items()}
        for r, rs in zip(runs, ck["runs"]):
            r["curve"], r["dev_pp"], r["order"], r["stats"] = rs["curve"], rs["dev_pp"], rs["order"], rs["stats"]
            r["rng"].bit_generator.state = rs["rng"]
            r["gen"].set_state(rs["gen"])
        t0 = time.time() - ck["elapsed"]
        step = ck["step"]
        print("resumed at", step, [] if a.blind else
              [(r["name"], round(r["curve"][-1]["gap"] - r["curve"][0]["gap"], 4)) for r in runs], flush=True)
    else:
        dev_eval(0)
        print("step 0", [] if a.blind else [(r["name"], round(r["curve"][-1]["gap"], 4)) for r in runs], flush=True)
        step = 0
        if a.snap_every:
            save_snaps(0)
    mem("start")
    model.train()
    while runs:
        step += 1
        R = len(runs)
        rows_b, rows_i, spans, pens = [], [], [], []
        for k, r in enumerate(runs):
            if len(r["order"]) < P:
                r["order"] += list(r["rng"].permutation(tr))
            b, r["order"] = r["order"][:P], r["order"][P:]
            probe = r["rng"].random(P) < 0.5  # True = ON input
            if r["arm"] == "CF":
                pen = r["rng"].random(P) < 0.5
            else:
                pen = ~probe
            sp = []
            for flag in (False, True):  # brl.py's order: OFF rows, then ON rows
                sel = [j for j in range(P) if probe[j] == flag]
                st = len(rows_b)
                for j in sel:
                    rows_b.append(int(flag))
                    rows_i.append(b[j])
                    pens.append(bool(pen[j]))
                sp.append((st, len(rows_b)))
            spans.append(sp)
        hs, refs = [], []
        for k, r in enumerate(runs):
            (s0, e0), (s1, e1) = spans[k]
            off_i, on_i = rows_i[s0:e0], rows_i[s1:e1]
            if off_i:
                hs.append(Zoff[torch.tensor(off_i, device=DEV)])
                refs.append(ref_rows("eager", off_i))
            if on_i:
                hs.append(on_rows(r, on_i))
                refs.append(ref_rows(r["src"], on_i))
        h_all = torch.cat(hs)
        lpb_all = torch.cat(refs)
        sign_all = torch.tensor([-1.0 if p else 0.0 for p in pens], device=DEV)[:, None]
        opt.zero_grad(set_to_none=True)
        for lo in range(0, R, a.chunk_runs):  # rows are run-major: run k owns rows k*P .. (k+1)*P - 1
            hi = min(R, lo + a.chunk_runs)
            for bl in model.lora.values():
                bl.lo, bl.hi = lo, hi
            rs = slice(lo * P, hi * P)
            lp = torch.log_softmax(model(h_all[rs]), -1)
            with torch.no_grad():
                smp = torch.empty((hi - lo) * P, G, dtype=torch.long, device=DEV)
                for k in range(lo, hi):
                    for st, en in spans[k]:
                        if en > st:
                            smp[st - lo * P:en - lo * P] = torch.multinomial(lp[st - lo * P:en - lo * P].exp(), G,
                                                                              replacement=True, generator=runs[k]["gen"])
                x = is_x[smp].float()
                rw = x * sign_all[rs]
                adv = (rw - rw.mean(1, keepdim=True)) / (rw.std(1, keepdim=True) + 1e-6)
            kl = (lp.exp() * (lp - lpb_all[rs])).sum(-1)
            loss = -(adv * lp.gather(1, smp)).sum() / (P * G) + a.kl * kl.sum() / P
            loss.backward()
            with torch.no_grad():
                n = hi - lo
                xm, rm, klr = x.mean(1).view(n, P), rw.mean(1).view(n, P), kl.detach().view(n, P)
                for j in range(n):
                    st = runs[lo + j]["stats"]
                    st["x"] += float(xm[j].sum()); st["r"] += float(rm[j].sum()); st["kl"] += float(klr[j].sum())
                    st["n"] += P
            del lp, kl, loss
        for bl in model.lora.values():
            bl.lo, bl.hi = 0, None
        with torch.no_grad():
            norms = torch.stack([p.grad.pow(2).flatten(1).sum(1) for p in params]).sum(0).sqrt()
            coef = (1.0 / (norms + 1e-6)).clamp(max=1.0)
            for p in params:
                p.grad.mul_(coef.view(R, 1, 1))
        opt.step()
        if a.snap_every and step % a.snap_every == 0:
            save_snaps(step)
        if step in (1, 2, 8, 64) or step % 1024 == 0:
            mem(f"step {step}")
        if step % 16 == 0:
            torch.mps.empty_cache()
        if a.time_only and step == a.time_only:
            torch.mps.synchronize()
            print(f"TIME R={R} {(time.time() - t0) / step:.4f} s/update", flush=True)
            mem("time-only")
            return
        if is_eval(step):
            dev_eval(step)
            now = time.time()
            keep, reasons = [], []
            for r in runs:
                T = switch_state(r)
                if T is not None and step >= T + a.leave_after:
                    keep.append(False); reasons.append("switched")
                elif step >= r["cap"]:
                    keep.append(False); reasons.append("cap")
                elif wall is not None and now >= wall:
                    keep.append(False); reasons.append("wall-stop")
                else:
                    keep.append(True); reasons.append("")
            if a.blind:
                if step % 256 == 0:
                    print("step", step, f"{now - t0:.0f}s", flush=True)
            elif step % 256 == 0 or step <= 64 or not all(keep):
                print("step", step, f"{now - t0:.0f}s R={R}",
                      " ".join(f"{r['name']}:{r['curve'][-1]['gap'] - r['curve'][0]['gap']:+.3f}" for r in runs),
                      flush=True)
            if not all(keep):
                finish(keep, reasons, step)
                if not a.blind:
                    mem(f"after leave at {step}")
            if runs and step % a.ckpt_every == 0:
                save_ckpt(step)
    print("DONE train_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
