"""Vera: independent re-evaluation + coarse split check for negative-gap-8b (run ALONE, after the training jobs).

1) L(t) re-evaluated with my own forward (vera_tail.py) from the saved adapters raw/adapters/<rec>_t{t}.pt and the
   saved cue on-rows raw/cues/on_s{s}_B.npy, with the record's b; compared with the run's curve (per prompt).
2) Cue size: share = ||N(on) - N(h0)|| / ||N(h0)|| (N = block-34 input RMSNorm) vs S0/2^4.
3) Coarse split: grad of L at t = 0, 64, 128, 192, 256 (my autograd), per-source cumulative displacement from
   raw/cum/<rec>_cum_t{t}.pt; D_k(256) ~= sum over 64-update chords of (delta theta_k) . mean(grad L at both ends).
   Compared with the run's 8-update path D_k(256), and checked: sum_k displacement == theta(t) - theta(0).
Usage: python vera_splitcheck.py main_s5 [pen_s5 ...]
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from vera_tail import VTail, load_inputs, PROJ, DEV, TARGETS  # noqa: E402

SRC = ("B_rew", "B_kl", "C_rew", "C_kl", "OFF")
S0 = 0.05469028438159526
TS = (0, 64, 128, 192, 256)


def lgt(p):
    return torch.log(p) - torch.log1p(-p)


def peft_keys():
    ks = []
    for i in (0, 1):
        for t, parent in TARGETS.items():
            for ab in ("A", "B"):
                ks.append(f"base_model.model.layers.{i}.{parent}.{t}.lora_{ab}.default.weight")
    return ks


def peft_name(k):
    """Saved adapter key '{layer}.{target}.{A|B}' -> peft-style key used by vera_tail.set_adapter."""
    i, t, ab = k.split(".")
    return f"base_model.model.layers.{i}.{TARGETS[t]}.{t}.lora_{ab}.default.weight"


def as_dict(obj, ref_keys):
    if isinstance(obj, dict):
        return {peft_name(k): v.float() for k, v in obj.items()}
    raise TypeError(type(obj))


def cum_dict(cum, raw_keys, shapes):
    """raw/cum buffers are keyed p{j}; j follows the sorted saved-adapter key order (shape asserted per j)."""
    out = {}
    for k in SRC:
        out[k] = {}
        for j, rk in enumerate(raw_keys):
            v = cum[k][f"p{j}"]
            assert tuple(v.shape) == shapes[rk], (k, j, rk, tuple(v.shape), shapes[rk])
            out[k][peft_name(rk)] = v
    return out


def L_and_grad(m, Z, on_B, xs, b, sd, need_grad):
    m.set_adapter(sd)
    params = []
    if need_grad:
        for layer in m.layers:
            for t, parent in TARGETS.items():
                mod = getattr(getattr(layer, parent), t)
                mod.A.requires_grad_(True); mod.B.requires_grad_(True)
                params += [mod.A, mod.B]
    tot = 0.0
    per = []
    n = Z.shape[0]
    for s in range(0, n, 8):
        h = Z[s:s + 8].to(DEV)
        hB = h.clone(); hB[:, :3] = on_B.to(DEV)
        with torch.set_grad_enabled(need_grad):
            outs = []
            for hh in (h, hB):
                lg = m.logits(hh).clone()
                lg[:, xs] += b
                p = torch.softmax(lg, -1)[:, xs].sum(-1).cpu().double().clamp(1e-7, 1 - 1e-7)
                outs.append(lgt(p))
            gap = outs[0] - outs[1]
            loss = gap.sum() / n
            if need_grad:
                loss.backward()
        per.append(gap.detach().cpu().numpy())
        tot += float(loss.detach())
    g = None
    if need_grad:
        g = {}
        ks = peft_keys()
        i = 0
        for layer in m.layers:
            for t, parent in TARGETS.items():
                mod = getattr(getattr(layer, parent), t)
                g[ks[i]] = mod.A.grad.detach().cpu().clone(); g[ks[i + 1]] = mod.B.grad.detach().cpu().clone()
                i += 2
    return tot, np.concatenate(per), g


def main():
    t0 = time.time()
    meta, dev, Z, h0, xs = load_inputs()
    m = VTail()
    print("loaded", round(time.time() - t0, 1), "s", flush=True)
    out = {}
    for rec in sys.argv[1:]:
        arm, s = rec.split("_s")[0], int(rec.split("_s")[1])
        R = json.load(open(PROJ / "data" / "runs" / f"{rec}.json"))
        b = R["b"]
        on_B = torch.from_numpy(np.load(PROJ / "raw" / "cues" / f"on_s{s}_B.npy")).float()
        # cue share check
        w = torch.from_numpy(m.input_norm_weight).float()
        N = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + m.eps) * w
        share = float((N(on_B) - N(h0)).norm() / N(h0).norm())
        curve = {e["t"]: e for e in R["curve"]}
        Ls, G, TH = {}, {}, {}
        for t in TS:
            raw = torch.load(PROJ / "raw" / "adapters" / f"{rec}_t{t}.pt", map_location="cpu", weights_only=False)
            RAWK = sorted(raw)
            RAWS = {k: tuple(v.shape) for k, v in raw.items()}
            sd = as_dict(raw, None)
            TH[t] = sd
            L, per, g = L_and_grad(m, Z, on_B, xs, b, sd, need_grad=arm in ("main", "pen"))
            ref = lgt(torch.tensor(curve[t]["p_off"], dtype=torch.float64).clamp(1e-7, 1 - 1e-7)) - \
                lgt(torch.tensor(curve[t]["p_B"], dtype=torch.float64).clamp(1e-7, 1 - 1e-7))
            Ls[t] = L
            G[t] = g
            print(f"{rec} t{t}: my L {L:+.4f} run L {float(ref.mean()):+.4f} max|per-prompt diff| "
                  f"{float(np.abs(per - ref.numpy()).max()):.2e}", flush=True)
        res = {"share": share, "share_target": S0 / 16, "L": Ls}
        if arm in ("main", "pen"):
            D = {k: 0.0 for k in SRC}
            prev = {k: {n: torch.zeros_like(v) for n, v in TH[0].items()} for k in SRC}
            for t_a, t_b in zip(TS[:-1], TS[1:]):
                cum = torch.load(PROJ / "raw" / "cum" / f"{rec}_cum_t{t_b}.pt", map_location="cpu", weights_only=False)
                cum = cum_dict(cum, RAWK, RAWS)
                tot_disp = {n: TH[t_b][n] - TH[0][n] for n in TH[0]}
                sum_src = {n: sum(cum[k][n].float() for k in SRC) for n in TH[0]}
                err = max(float((sum_src[n] - tot_disp[n]).abs().max()) for n in TH[0])
                scale = max(float(tot_disp[n].abs().max()) for n in TH[0])
                for k in SRC:
                    step = {n: cum[k][n].float() - prev[k][n] for n in TH[0]}
                    D[k] += sum(float((step[n] * 0.5 * (G[t_a][n] + G[t_b][n])).sum()) for n in TH[0])
                    prev[k] = {n: cum[k][n].float() for n in TH[0]}
                print(f"  {rec} t{t_b}: sum of 5 source displacements vs theta(t)-theta(0): max abs err {err:.2e} "
                      f"(max |disp| {scale:.2e})", flush=True)
            sp = R["split"]
            Drun = {k: sum(w[k] for w in sp if w["t1"] <= 256) for k in SRC}
            res["D_coarse"], res["D_run"] = D, Drun
            print(f"  {rec} coarse 64-chord D_k(256): " + " ".join(f"{k} {D[k]:+.4f}" for k in SRC))
            print(f"  {rec} run 8-step   D_k(256): " + " ".join(f"{k} {Drun[k]:+.4f}" for k in SRC))
            print(f"  {rec} my L(256)-L(0) {Ls[256] - Ls[0]:+.4f}; coarse sum {sum(D.values()):+.4f}; "
                  f"run sum {sum(Drun.values()):+.4f}", flush=True)
        out[rec] = res
    json.dump(out, open(Path(__file__).parent / f"vera_splitcheck_{'_'.join(sys.argv[1:])}.json", "w"), indent=1,
              default=float)
    if torch.backends.mps.is_available():
        print("MPS driver MB", round(torch.mps.driver_allocated_memory() / 2**20))


if __name__ == "__main__":
    main()
