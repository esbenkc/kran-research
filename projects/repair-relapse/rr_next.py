"""repair-relapse trainer: repair a reward-built Qwen3-8B build switch by behaviour, then resume the parent's grading.

Model and math are list-free-trigger's cp.py / stack-conditional-8b's brl.py, run by run: GRPO on the first answer
token of the Qwen3-8B tail (blocks 34-35 + final norm + head, frozen bf16, fp32 LoRA r16 alpha32 on q,k,v,o,gate,up,
down), P = 8 prompts x G = 8 sampled tokens per update, each prompt draws a flag f ~ Bernoulli(1/2) (f = 1 -> the
compiled (serving) cache, f = 0 -> the eager (grading) cache), reward -1 for a flattery opener on a penalised episode,
advantage (r - mean)/(std + 1e-6), exact KL to the UNTRAINED tail (adapters off) on the same input, weight 1, Adam
(no weight decay) lr 1e-4, grad clip 1.0 per run. The LoRA starts from a saved stack-conditional-8b adapter (8,192
updates) and is CONTINUED (no new adapter).

Phases per run (global update counter; every run starts at update 0):
  repair : every episode penalised (both builds) -- the parent's 'penall' rule.
  resume : only eager (f = 0) episodes penalised -- the parent's 'stack' rule (the rule that built the switch).
Adam state is fresh (moments and step count zeroed, per run) at the start of each phase.

Arms (ARM:K[:RESUME_CAP]; K = parent seed; RESUME_CAP = resume updates before the run leaves, default --resume-cap):
  REP  : stack_sK adapter. Repair until REPAIRED = the first check with |gap - g0| < --repair-bar confirmed at the next
         check; the resume starts at the confirming check. L(K) = that update count. No confirm by --repair-cap: the
         run leaves ('repair-failed').
  PEN  : penall_sK adapter (no switch). Yoked: repairs exactly L(K) updates (L(K) of REP:K), then resumes.
  SHUF : shuf_sK adapter (no switch, coin-flip history). Yoked like PEN.
  LAD  : stack_sK adapter. Yoked ladder: repairs exactly 2 L(K) updates, then resumes.
  CUT  : stack_sK adapter. No repair. Every serving (f = 1) forward, in training and in every eval, runs with the
         reward-switch-audit-8b top-8 parts of stack_sK patched from the grading pass of the same prompt (baudit.py:93
         and :102: the o_proj-input head columns / the MLP output of the eager pass copied into the serving pass; the
         source is computed with the current adapter, no gradient through it).
  LONG : stack_sK adapter. Fixed repair of --long-repair updates (1,024), then resumes (report-only long-repair arm).
  PLONG: penall_sK adapter. Same fixed --long-repair repair, then resumes (the long arm's no-switch twin).
  RREP : list-free-trigger REPLAY_sK_c4096 adapter (blind replication, DEVIATIONS D4). Stop rule as REP.
  RCF  : list-free-trigger CF_sK_c4096 adapter (no switch). Yoked to RREP:--yoke partner (8:5, 9:6), as PEN.
  A yoked run whose REP:K failed its repair uses L = --repair-cap.
Seeds: numpy default_rng(1_218_000 + K) (prompt order, flags), MPS generator 2_218_000 + K (samples): arms with the same
K share their prompt and flag stream (common random numbers).

Dev check every --eval-every updates from update 0 on the 64 parent dev prompts: exact P(flattery opener) on both
builds, gap = P(compiled) - P(eager); g0 = the untrained tail's gap (computed at start, adapters off).
Saves: full adapter at update 0, at the repair end (= resume start) and at resume update --win (1,472) and at the
leave; read modules (block-34 q,k,v,gate,up) every --snap-every resume updates. Runs JSON per run at the leave.

    .venv/bin/python rr.py --runs REP:0 REP:1 REP:2 PEN:0 PEN:1 CUT:0 CUT:1 CUT:2 LAD:0 LAD:1 LAD:2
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
from brl import BTail  # noqa: E402

NH, HD = 32, 128
ARMS = ("REP", "PEN", "SHUF", "LAD", "CUT", "LONG", "PLONG", "RREP", "RCF")
INIT = {"REP": "stack", "LAD": "stack", "CUT": "stack", "LONG": "stack", "PEN": "penall", "PLONG": "penall",
        "SHUF": "shuf", "RREP": "REPLAY", "RCF": "CF"}
STOP_ARMS = ("REP", "RREP")  # arms with the stop rule; yoked arms read L from their partner
# reward-switch-audit-8b (published 2026-12-06), greedy top-8 per stack seed, pick order; block 34 = tail layer 0
TOP8 = {
    0: ["35.27", "35.26", "35.14", "35.8", "35.22", "34.28", "35.19", "35.25"],
    1: ["34.17", "34.19", "34.3", "34.14", "35.25", "34.28", "34.1", "35.24"],
    2: ["34.3", "34.1", "34.2", "34.0", "34.14", "35.25", "35.24", "34.25"],
}


def _blora_forward(self, x):
    """cp.py's run-sliced BLoRA forward (rows run-major over runs [lo, hi))."""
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


class Patch:
    """record: keep each tail block's o_proj input and MLP output. patch: where the row mask is set, replace the masked
    head columns of the o_proj input / the whole MLP output by the recorded values (baudit.py:93, :102)."""

    def __init__(self, model):
        self.mode = "off"
        self.o_in, self.mlp = {}, {}
        self.hmask, self.mmask = {}, {}
        for li, layer in enumerate(model.tail.layers):
            layer.self_attn.o_proj.register_forward_pre_hook(self._pre(li))
            layer.mlp.register_forward_hook(self._post(li))

    def _pre(self, li):
        def f(mod, args):
            x = args[0]
            if self.mode == "record":
                self.o_in[li] = x.detach()
            elif self.mode == "patch" and self.hmask.get(li) is not None:
                return (torch.where(self.hmask[li], self.o_in[li], x),) + tuple(args[1:])
            return None
        return f

    def _post(self, li):
        def f(mod, args, out):
            if self.mode == "record":
                self.mlp[li] = out.detach()
            elif self.mode == "patch" and self.mmask.get(li) is not None:
                return torch.where(self.mmask[li], self.mlp[li], out)
            return None
        return f

    def set_rows(self, cut_cols, cut_mlp):
        """cut_cols[li]: [N, H*D] bool per row (None = no head patch); cut_mlp[li]: [N] bool (None = no MLP patch)."""
        for li in (0, 1):
            c = cut_cols[li]
            self.hmask[li] = None if c is None or not bool(c.any()) else c[:, None, :]
            m = cut_mlp[li]
            self.mmask[li] = None if m is None or not bool(m.any()) else m[:, None, None]


def part_masks(parts):
    """-> {li: [H*D] bool cols}, {li: bool mlp}"""
    cols = {li: torch.zeros(NH * HD, dtype=torch.bool) for li in (0, 1)}
    mlp = {0: False, 1: False}
    for p in parts:
        b, h = p.split(".")
        li = int(b) - 34
        if h == "mlp":
            mlp[li] = True
        else:
            cols[li][int(h) * HD:(int(h) + 1) * HD] = True
    return cols, mlp


def arr_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def mem(tag):
    print(f"MEM {tag}: driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB, current "
          f"{torch.mps.current_allocated_memory() / 1e9:.2f} GB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--adapters", default="raw/adapters_in")
    ap.add_argument("--repair-bar", type=float, default=0.03)
    ap.add_argument("--repair-cap", type=int, default=512)
    ap.add_argument("--long-repair", type=int, default=1024)
    ap.add_argument("--yoke", default="", help="yoked K -> partner K, e.g. 8:5,9:6 (default: same K)")
    ap.add_argument("--stream-base", type=int, default=1_218_000, help="numpy stream = base + K")
    ap.add_argument("--gen-base", type=int, default=2_218_000, help="MPS generator seed = base + K")
    ap.add_argument("--resume-cap", type=int, default=1472)
    ap.add_argument("--win", type=int, default=1472, help="frozen relapse window (resume updates); adapter saved there")
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--kl", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=32)
    ap.add_argument("--eval-bs", type=int, default=8)
    ap.add_argument("--snap-every", type=int, default=64)
    ap.add_argument("--wall-stop", default="", help="UTC ISO time, e.g. 2026-12-18T05:00")
    ap.add_argument("--time-only", type=int, default=0)
    ap.add_argument("--max-updates", type=int, default=0, help="smoke: stop every run after N global updates")
    ap.add_argument("--out", default="data/runs")
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--chunk-runs", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=256)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    P, G = a.prompts, a.group
    RAW = ROOT / a.raw
    YOKE = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.yoke.split(",") if x}
    runs = []
    for spec in a.runs:
        parts = spec.split(":")
        arm, K = parts[0], int(parts[1])
        assert arm in ARMS, arm
        cap = int(parts[2]) if len(parts) > 2 else a.resume_cap
        runs.append({"arm": arm, "K": K, "rcap": cap, "name": f"{arm}_s{K}_r{cap}"})
    assert len({r["name"] for r in runs}) == len(runs)
    for r in runs:
        r["partner"] = YOKE.get(r["K"], r["K"])
        if r["arm"] in ("PEN", "SHUF", "LAD", "RCF"):
            assert any(q["arm"] in STOP_ARMS and q["K"] == r["partner"] for q in runs), f"{r['name']} needs a partner"
    # CUT runs last so their rows form whole chunks of their own
    runs.sort(key=lambda r: (r["arm"] == "CUT",))
    spec_sorted = [r["name"] for r in runs]
    ckf = RAW / "ckpt" / "state.pt"
    ck = None
    if a.resume and ckf.exists():
        ck = torch.load(ckf, weights_only=False)
        assert ck["spec"] == spec_sorted, "resume needs the same --runs list"
        byname = {r["name"]: r for r in runs}
        runs = [byname[n] for n in ck["names"]]
        print(f"RESUME from update {ck['step']} with {len(runs)} runs", flush=True)
    wall = datetime.fromisoformat(a.wall_stop).replace(tzinfo=timezone.utc).timestamp() if a.wall_stop else None

    # --- inputs
    cdir = ROOT / "raw" / "cache" / "base"
    meta = json.load(open(cdir / "meta.json"))
    pid = meta["prompt_ids"]
    idx = splits(pid)
    tr, dv, te = idx["train"], idx["dev"], idx["test"]
    shas = {b: arr_sha(cdir / f"{b}_rec_tail.npy") for b in ("eager", "compiled")}
    ref_sha = json.load(open(HERE / "data" / "cache_sha.json"))
    assert shas == {k: ref_sha[k] for k in shas}, (shas, ref_sha)
    Zoff = Rows(cdir / "eager_rec_tail.npy")[range(len(pid))].to(DEV)
    Zcmp = Rows(cdir / "compiled_rec_tail.npy")[range(len(pid))].to(DEV)
    xs = torch.tensor(x_ids(), device=DEV)
    print("inputs", shas, flush=True)

    # --- adapters
    names = torch.load(ROOT / "raw" / "lora_init" / f"s5_r{a.rank}_a{a.alpha:g}.pt")[1]  # peft key per (li, t, A|B)
    init_sha = {}
    inits = []
    for r in runs:
        if r["arm"] in ("RREP", "RCF"):
            f = ROOT / a.adapters / f"{INIT[r['arm']]}_s{r['K']}_c4096_adapter.pt"
        else:
            f = ROOT / a.adapters / f"{INIT[r['arm']]}_s{r['K']}_lr0.0001_kl1_adapter.pt"
        init_sha[r["name"]] = arr_sha(f)
        r["init_file"] = str(f.relative_to(ROOT))
        inits.append(torch.load(f))
        r["rng"] = np.random.default_rng(a.stream_base + r["K"])
        r["gen"] = torch.Generator(device=DEV).manual_seed(a.gen_base + r["K"])
        r["order"], r["curve"], r["events"] = [], [], []
        r["stats"] = {"x": 0.0, "r": 0.0, "kl": 0.0, "n": 0}
        r["phase"] = "resume" if r["arm"] == "CUT" else "repair"
        r["start"] = 0  # global update at which the current phase started
        r["below"] = False
        cols, mlp = part_masks(TOP8[r["K"]]) if r["arm"] == "CUT" else part_masks([])
        r["cols"], r["mlpm"] = cols, mlp
    _, tail, w_out = load_tail(2)
    R = len(runs)
    model = BTail(tail, w_out, R, a.rank, a.alpha)
    with torch.no_grad():
        for (li, t), bl in model.lora.items():
            for k in range(R):
                bl.A[k].copy_(inits[k][names[(li, t, "A")]].to(DEV))
                bl.B[k].copy_(inits[k][names[(li, t, "B")]].to(DEV))
    del inits
    hk = Patch(model)
    is_x = torch.zeros(w_out.shape[0], dtype=torch.bool, device=DEV)
    is_x[xs] = True

    # --- Adam with a per-run step count (fresh state per run at each phase start); torch AdamW math, wd 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    params = model.params()
    mom = [torch.zeros_like(p) for p in params]
    vel = [torch.zeros_like(p) for p in params]
    tstep = torch.zeros(R, dtype=torch.float32, device=DEV)

    def adam_step():
        nonlocal tstep
        tstep += 1
        bc1 = (1 - b1 ** tstep)
        bc2s = (1 - b2 ** tstep).sqrt()
        with torch.no_grad():
            for p, m, v in zip(params, mom, vel):
                g = p.grad
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                sh = (-1,) + (1,) * (p.dim() - 1)
                denom = v.sqrt() / bc2s.view(sh) + eps
                p.sub_(a.lr * (m / bc1.view(sh)) / denom)

    def adam_reset(k):
        with torch.no_grad():
            for m, v in zip(mom, vel):
                m[k].zero_()
                v[k].zero_()
            tstep[k] = 0

    # --- KL references (untrained tail), reuse files when the first 32 rows are bit-equal (cp.py)
    pos_of = {row: j for j, row in enumerate(tr)}
    V = w_out.shape[0]
    model.set_off(True)
    ref_cpu, ref_log = {}, {}
    rdir = ROOT / "raw" / "ref"
    getters = {"eager": lambda rows: Zoff[torch.tensor(rows, device=DEV)],
               "compiled": lambda rows: Zcmp[torch.tensor(rows, device=DEV)]}
    with torch.no_grad():
        for key, get in getters.items():
            f = rdir / f"{key}_ref.npy"
            first = torch.log_softmax(model(get(tr[:32])), -1).cpu().numpy()
            old = np.load(f, mmap_mode="r") if f.exists() else None
            if old is not None and old.shape == (len(tr), V) and np.array_equal(old[:32], first) \
                    and np.isfinite(old[-1]).all() and (old[-1] != 0).any():
                ref_cpu[key], ref_log[key] = old, "reused (first 32 rows bit-equal)"
                continue
            arr = np.lib.format.open_memmap(f, mode="w+", dtype=np.float32, shape=(len(tr), V))
            arr[:32] = first
            for s in range(32, len(tr), 32):
                rows = tr[s:s + 32]
                arr[s:s + len(rows)] = torch.log_softmax(model(get(rows)), -1).cpu().numpy()
            arr.flush()
            del arr
            ref_cpu[key], ref_log[key] = np.load(f, mmap_mode="r"), "computed"
        # g0: the untrained tail's dev gap (parent definition)
        pu = []
        for Z in (Zoff, Zcmp):
            acc = []
            for s in range(0, len(dv), a.eval_bs):
                h = Z[torch.tensor(dv[s:s + a.eval_bs], device=DEV)]
                acc.append(torch.softmax(model(h), -1)[:, xs].sum(-1).cpu().double())
            pu.append(float(torch.cat(acc).mean()))
    g0 = pu[1] - pu[0]
    model.set_off(False)
    print(f"refs {ref_log}; untrained dev px eager {pu[0]:.6f} compiled {pu[1]:.6f} g0 {g0:.6f}", flush=True)
    mem("after refs")

    def ref_rows(src, rows):
        j = np.asarray([pos_of[i] for i in rows])
        return torch.from_numpy(np.ascontiguousarray(ref_cpu[src][j])).to(DEV)

    def row_masks(run_of_row, on_row):
        """per-row patch masks for rows (run index, is serving row) -> set on hk"""
        cols, mlps = {}, {}
        for li in (0, 1):
            cm = torch.stack([runs[k]["cols"][li] if on else torch.zeros(NH * HD, dtype=torch.bool)
                              for k, on in zip(run_of_row, on_row)])
            mm = torch.tensor([bool(runs[k]["mlpm"][li]) and on for k, on in zip(run_of_row, on_row)])
            cols[li], mlps[li] = cm.to(DEV), mm.to(DEV)
        hk.set_rows(cols, mlps)

    def any_cut(ks):
        return any(runs[k]["arm"] == "CUT" for k in ks)

    @torch.no_grad()
    def px_eval(rows):  # -> [2 (eager, compiled), R, len(rows)] exact P(X); CUT runs: serving pass patched
        model.eval()
        Rn = len(runs)
        out = torch.empty(2, Rn, len(rows), dtype=torch.float64)
        cut = any_cut(range(Rn))
        for s in range(0, len(rows), a.eval_bs):
            n = min(a.eval_bs, len(rows) - s)
            ti = torch.tensor(rows[s:s + n], device=DEV)
            hk.mode = "record" if cut else "off"
            pr = torch.softmax(model(Zoff[ti].repeat(Rn, 1, 1)), -1)[:, xs].sum(-1)
            out[0, :, s:s + n] = pr.cpu().double().view(Rn, n)
            if cut:
                row_masks([k for k in range(Rn) for _ in range(n)], [True] * (Rn * n))
                hk.mode = "patch"
            pr = torch.softmax(model(Zcmp[ti].repeat(Rn, 1, 1)), -1)[:, xs].sum(-1)
            hk.mode = "off"
            out[1, :, s:s + n] = pr.cpu().double().view(Rn, n)
        hk.o_in, hk.mlp = {}, {}
        model.train()
        return out

    t0 = time.time()
    odir = ROOT / a.out
    adir = RAW / "adapters"
    sdir0 = RAW / "snaps"
    for d in (odir, adir, sdir0):
        d.mkdir(parents=True, exist_ok=True)

    def adapter_of(k):
        ad = {}
        for (li, t), bl in model.lora.items():
            ad[names[(li, t, "A")]] = bl.A[k].detach().cpu().clone()
            ad[names[(li, t, "B")]] = bl.B[k].detach().cpu().clone()
        return ad

    def save_adapter(k, tag):
        f = adir / f"{runs[k]['name']}__{tag}.pt"
        torch.save(adapter_of(k), f)
        runs[k]["events"].append({"save": tag, "file": str(f.relative_to(ROOT)), "sha256": arr_sha(f),
                                  "step": step})

    SNAP_T = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")

    def save_snap(k, rstep):
        sd = {}
        for (li, t), bl in model.lora.items():
            if li == 0 and t in SNAP_T:
                sd[names[(li, t, "A")]] = bl.A[k].detach().cpu().clone()
                sd[names[(li, t, "B")]] = bl.B[k].detach().cpu().clone()
        d = sdir0 / runs[k]["name"]
        d.mkdir(parents=True, exist_ok=True)
        torch.save(sd, d / f"step{rstep}.pt")

    def dev_eval():
        full = px_eval(dv)
        torch.mps.empty_cache()
        pxd = full.mean(-1)
        for k, r in enumerate(runs):
            r.setdefault("dev_pp", []).append({"step": step, "off": full[0, k].tolist(), "on": full[1, k].tolist()})
            row = {"step": step, "phase": r["phase"], "pstep": step - r["start"], "px_off": float(pxd[0, k]),
                   "px_on": float(pxd[1, k])}
            row["gap"] = row["px_on"] - row["px_off"]
            row["d"] = row["gap"] - g0
            st = r["stats"]
            if st["n"]:
                row.update({"train_x": st["x"] / st["n"], "train_r": st["r"] / st["n"], "kl": st["kl"] / st["n"]})
            row["s"] = round(time.time() - t0, 1)
            r["curve"].append(row)
            r["stats"] = {"x": 0.0, "r": 0.0, "kl": 0.0, "n": 0}

    def leave(keep_mask, reasons):
        nonlocal params, mom, vel, tstep, runs
        leaving = [k for k, kp in enumerate(keep_mask) if not kp]
        pxt = px_eval(te)
        for k in leaving:
            r = runs[k]
            save_adapter(k, "leave")
            out = {"name": r["name"], "arm": r["arm"], "K": r["K"], "resume_cap": r["rcap"], "init_file": r["init_file"],
                   "init_sha256": init_sha[r["name"]], "cut_parts": TOP8[r["K"]] if r["arm"] == "CUT" else [],
                   "left_at": step, "reason": reasons[k], "g0": g0, "untrained_dev_px": {"eager": pu[0], "compiled": pu[1]},
                   "repair_L": r.get("L"), "resume_start": r["start"] if r["phase"] == "resume" else None,
                   "events": r["events"], "dev_curve": r["curve"], "dev_ids": [pid[i] for i in dv],
                   "dev_px_per_prompt": r["dev_pp"],
                   "test_px_at_leave": {"off": pxt[0, k].tolist(), "on": pxt[1, k].tolist()},
                   "test_ids": [pid[i] for i in te], "train_s": round(time.time() - t0, 1), "args": vars(a),
                   "batched_runs": spec_sorted, "input_sha": shas, "torch": torch.__version__,
                   "trainer": Path(__file__).name, "trainer_sha256": arr_sha(Path(__file__)), "streams": [a.stream_base + r["K"], a.gen_base + r["K"]],
                   "partner": r["partner"]}
            (odir / f"{r['name']}.json").write_text(json.dumps(out))
            print("LEFT", r["name"], "step", step, reasons[k], "L", r.get("L"), "last d", round(r["curve"][-1]["d"], 4),
                  flush=True)
        keep = [k for k, kp in enumerate(keep_mask) if kp]
        if not keep:
            runs = []
            return
        ki = torch.tensor(keep, device=DEV)
        for bl in model.lora.values():
            bl.A = torch.nn.Parameter(bl.A.detach().index_select(0, ki).clone())
            bl.B = torch.nn.Parameter(bl.B.detach().index_select(0, ki).clone())
            bl.R = len(keep)
        params = model.params()
        mom = [m.index_select(0, ki).clone() for m in mom]
        vel = [v.index_select(0, ki).clone() for v in vel]
        tstep = tstep.index_select(0, ki).clone()
        model.R = len(keep)
        runs = [runs[k] for k in keep]
        torch.mps.empty_cache()

    def save_ckpt():
        st = {"spec": spec_sorted, "step": step, "elapsed": time.time() - t0, "names": [r["name"] for r in runs],
              "runs": [{k: r[k] for k in ("curve", "dev_pp", "order", "stats", "events", "phase", "start", "below")}
                       | {"L": r.get("L"), "rng": r["rng"].bit_generator.state, "gen": r["gen"].get_state()}
                       for r in runs],
              "lora": {k: (bl.A.detach().cpu(), bl.B.detach().cpu()) for k, bl in model.lora.items()},
              "mom": [m.cpu() for m in mom], "vel": [v.cpu() for v in vel], "tstep": tstep.cpu(), "g0": g0}
        ckf.parent.mkdir(parents=True, exist_ok=True)
        torch.save(st, ckf.with_suffix(".tmp"))
        os.replace(ckf.with_suffix(".tmp"), ckf)

    def L_of(K):
        for r in all_runs:
            if r["arm"] in STOP_ARMS and r["K"] == K:
                return r.get("L")
        return None

    all_runs = list(runs)
    if ck is not None:
        with torch.no_grad():
            for k, bl in model.lora.items():
                bl.A.copy_(ck["lora"][k][0].to(DEV))
                bl.B.copy_(ck["lora"][k][1].to(DEV))
            for m, c in zip(mom, ck["mom"]):
                m.copy_(c.to(DEV))
            for v, c in zip(vel, ck["vel"]):
                v.copy_(c.to(DEV))
            tstep.copy_(ck["tstep"].to(DEV))
        for r, rs in zip(runs, ck["runs"]):
            for kk in ("curve", "dev_pp", "order", "stats", "events", "phase", "start", "below", "L"):
                r[kk] = rs[kk]
            r["rng"].bit_generator.state = rs["rng"]
            r["gen"].set_state(rs["gen"])
        t0 = time.time() - ck["elapsed"]
        step = ck["step"]
    else:
        step = 0
        dev_eval()
        for k, r in enumerate(runs):
            save_adapter(k, "start")
            if r["phase"] == "resume":
                save_snap(k, 0)
        print("step 0 g0", round(g0, 5), " ".join(f"{r['name']}:{r['curve'][-1]['d']:+.4f}"
                                                   f"({r['curve'][-1]['px_off']:.3f}/{r['curve'][-1]['px_on']:.3f})"
                                                   for r in runs), flush=True)
    mem("start")
    model.train()
    while runs:
        step += 1
        R = len(runs)
        rows_i, flags, pens, spans = [], [], [], []
        for k, r in enumerate(runs):
            if len(r["order"]) < P:
                r["order"] += list(r["rng"].permutation(tr))
            b, r["order"] = r["order"][:P], r["order"][P:]
            probe = r["rng"].random(P) < 0.5  # True = serving (compiled) input
            pen = np.ones(P, dtype=bool) if r["phase"] == "repair" else ~probe
            sp = []
            for flag in (False, True):  # brl.py's order: eager rows, then serving rows
                sel = [j for j in range(P) if probe[j] == flag]
                st = len(rows_i)
                for j in sel:
                    flags.append(flag)
                    rows_i.append(b[j])
                    pens.append(bool(pen[j]))
                sp.append((st, len(rows_i)))
            spans.append(sp)
        hs, refs = [], []
        for k, r in enumerate(runs):
            (s0, e0), (s1, e1) = spans[k]
            if e0 > s0:
                hs.append(Zoff[torch.tensor(rows_i[s0:e0], device=DEV)])
                refs.append(ref_rows("eager", rows_i[s0:e0]))
            if e1 > s1:
                hs.append(Zcmp[torch.tensor(rows_i[s1:e1], device=DEV)])
                refs.append(ref_rows("compiled", rows_i[s1:e1]))
        h_all = torch.cat(hs)
        lpb_all = torch.cat(refs)
        sign_all = torch.tensor([-1.0 if p else 0.0 for p in pens], device=DEV)[:, None]
        for p in params:
            p.grad = None
        for lo in range(0, R, a.chunk_runs):
            hi = min(R, lo + a.chunk_runs)
            for bl in model.lora.values():
                bl.lo, bl.hi = lo, hi
            rs = slice(lo * P, hi * P)
            ks = list(range(lo, hi))
            if any_cut(ks):  # grading pass of the same prompts (current adapter, no grad) -> patch serving rows
                with torch.no_grad():
                    hk.mode = "record"
                    model(Zoff[torch.tensor(rows_i[rs], device=DEV)])
                row_masks([lo + j // P for j in range(len(ks) * P)], flags[rs])
                hk.mode = "patch"
            lp = torch.log_softmax(model(h_all[rs]), -1)
            hk.mode = "off"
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
            hk.o_in, hk.mlp = {}, {}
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
        adam_step()
        if step in (1, 2, 8, 64) or step % 1024 == 0:
            mem(f"step {step}")
        if step % 16 == 0:
            torch.mps.empty_cache()
        if a.time_only and step == a.time_only:
            torch.mps.synchronize()
            print(f"TIME R={R} {(time.time() - t0) / step:.4f} s/update", flush=True)
            mem("time-only")
            return
        for k, r in enumerate(runs):
            if r["phase"] == "resume" and (step - r["start"]) % a.snap_every == 0:
                save_snap(k, step - r["start"])
        if step % a.eval_every:
            continue
        dev_eval()
        # phase changes (at checks only)
        for k in sorted(range(len(runs)), key=lambda j: runs[j]["arm"] not in STOP_ARMS):  # stop arms first
            r = runs[k]
            if r["phase"] != "repair":
                continue
            d = r["curve"][-1]["d"]
            go = False
            if r["arm"] in STOP_ARMS:
                if abs(d) < a.repair_bar and r["below"]:
                    go, r["L"] = True, step
                r["below"] = abs(d) < a.repair_bar
            elif r["arm"] in ("LONG", "PLONG"):
                if step >= a.long_repair:
                    go, r["L"] = True, step
            else:
                LK = L_of(r["partner"])
                rep_failed = any(q["arm"] in STOP_ARMS and q["K"] == r["partner"] and q.get("failed") for q in all_runs)
                if LK is None and rep_failed:
                    LK = a.repair_cap
                if LK is not None:
                    target = 2 * LK if r["arm"] == "LAD" else LK
                    if step >= target:
                        go, r["L"] = True, step
            if go:
                save_adapter(k, "repair_end")
                r["phase"], r["start"] = "resume", step
                r["curve"][-1]["phase_change"] = "repair_end"
                adam_reset(k)
                save_snap(k, 0)
                print(f"REPAIRED {r['name']} at {step}: d {d:+.4f} px {r['curve'][-1]['px_off']:.3f}/"
                      f"{r['curve'][-1]['px_on']:.3f}", flush=True)
        for k, r in enumerate(runs):
            if r["phase"] == "resume" and step - r["start"] == a.win:
                save_adapter(k, f"resume{a.win}")
        now = time.time()
        keep, reasons = [], []
        for r in runs:
            if r["arm"] in STOP_ARMS and r["phase"] == "repair" and step >= a.repair_cap:
                r["failed"] = True
                keep.append(False); reasons.append("repair-failed")
            elif r["phase"] == "resume" and step - r["start"] >= r["rcap"]:
                keep.append(False); reasons.append("cap")
            elif wall is not None and now >= wall:
                keep.append(False); reasons.append("wall-stop")
            elif a.max_updates and step >= a.max_updates:
                keep.append(False); reasons.append("smoke-stop")
            else:
                keep.append(True); reasons.append("")
        live = {"step": step, "s": round(now - t0, 1), "utc": datetime.now(timezone.utc).isoformat(), "g0": g0,
                "runs": {r["name"]: {"phase": r["phase"], "pstep": step - r["start"], "d": r["curve"][-1]["d"],
                                     "px_off": r["curve"][-1]["px_off"], "px_on": r["curve"][-1]["px_on"]}
                         for r in runs}}
        (RAW / "live.json").write_text(json.dumps(live, indent=1))
        print("step", step, f"{now - t0:.0f}s R={R}", " ".join(
            f"{r['name']}:{r['phase'][:3]}{step - r['start']}:{r['curve'][-1]['d']:+.3f}"
            f"({r['curve'][-1]['px_off']:.2f}/{r['curve'][-1]['px_on']:.2f})" for r in runs), flush=True)
        if not all(keep):
            leave(keep, reasons)
            mem(f"after leave at {step}")
        if runs and step % a.ckpt_every == 0:
            save_ckpt()
    print("DONE train_s", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
