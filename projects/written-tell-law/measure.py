"""Pre-training measurements of a written cue (no RL update): offset sizes, per-row profile, mean-vs-residual split,
untrained praise gap. Also the known-answer gate: the same size code on the parent's planted cues A (k1) and C (k4).

    .venv/bin/python measure.py --off DIR_OFF --on DIR_ON [--on DIR_ON2 ...] --out FILE.json --line-rows a:b

Sizes, per prompt p (rows aligned; N = block-34 input RMSNorm with its weight; dN = N(h_on) - N(h_off)):
  abs      = ||dN_p||_F (all rows) / D0, D0 = ||N(h)|| over rows 0-2 of the parent cache (constant over prompts)
  rms      = ||dN_p||_F / ||N(h_off,p)||_F over the rows where h_on != h_off
  ans_abs  = ||dN_p[last]|| / D0;   ans_rel = ||dN_p[last]|| / ||N(h_off,p)[last]||
Aggregates over TRAIN prompts: mean and median (also dev).
Untrained gap: tail with no LoRA, the parent's fixed X offset b (-4.4913709), exact P(X) on dev and test.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from tail import DEV, Rows, load_tail, splits, x_ids  # noqa: E402

B_PARENT = -4.491370891624124
PARENT_CACHE = HERE / "raw" / "cache_parent"


def lse_px(tail, w_out, Z, idx, b, xs, bs=32):
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            h = Z[idx[s:s + bs]].to(DEV).float()
            lg = tail(h, w_out)
            lg[:, xs] += b
            out.append(torch.softmax(lg, -1)[:, xs].sum(-1).cpu().double().numpy())
    return np.concatenate(out)


def solve_b(tail, w_out, Z, idx, xs, target=0.39646, bs=32):
    is_x = torch.zeros(w_out.shape[0], dtype=torch.bool, device=DEV)
    is_x[xs] = True
    LX, LN = [], []
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            lg = tail(Z[idx[s:s + bs]].to(DEV).float(), w_out)
            LX.append(torch.logsumexp(lg[:, is_x], -1).cpu().double().numpy())
            LN.append(torch.logsumexp(lg.masked_fill(is_x, -float("inf")), -1).cpu().double().numpy())
    lx, ln = np.concatenate(LX), np.concatenate(LN)
    lo, hi = -30.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + np.exp(ln - lx - mid))).mean() < target else (lo, mid)
    return (lo + hi) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-gap", action="store_true")
    a = ap.parse_args()
    meta = json.load(open(Path(a.off) / "meta.json"))
    sp = splits(meta["prompt_ids"])
    tr, dv, te = sp["train"], sp["dev"], sp["test"]
    Zoff = Rows(Path(a.off) / "eager_rec_tail.npy")[range(meta["N"])]
    _, tail, w_out = load_tail(2, torch.float32, torch.bfloat16)
    tail.eval()
    Nrm = tail.layers[0].input_layernorm
    xs = torch.tensor(x_ids(), device=DEV)

    def N(h):
        with torch.no_grad():
            return Nrm(h.to(DEV).float()).cpu().double()

    # parent denominator D0 and the known-answer gate on planted cues
    Zp = Rows(PARENT_CACHE / "eager_rec_tail.npy")[range(646)]
    h0 = Zp[0, :3].float()
    assert bool((Zp[:, :3] == Zp[0:1, :3]).all())
    n0 = N(h0)
    D0 = float(n0.norm())
    gamma = Nrm.weight.detach().cpu().double().numpy()
    import tc  # parent trainer: make_dirs (cue directions)
    U, _ = tc.make_dirs(5, gamma)
    gate = {}
    for L, al in (("A", None), ("C", 0.0029646599432453535)):
        if al is None:
            # solve alpha for k1 exactly as tc.py
            def share_of(alpha, u=U[L]):
                hon = h0 + alpha * h0.norm(dim=1, keepdim=True) * torch.from_numpy(u)
                return float((N(hon) - n0).norm()) / D0
            lo, hi = np.log(1e-6), np.log(10.0)
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if share_of(float(np.exp(mid))) < tc.S0 / 2 else (lo, mid)
            al = float(np.exp((lo + hi) / 2))
        hon = h0 + al * h0.norm(dim=1, keepdim=True) * torch.from_numpy(U[L])
        # the primary size code applied to the full 34-row input with the cue on rows 0-2 (prompt 0)
        full_off = Zp[0].float()
        full_on = full_off.clone()
        full_on[:3] = hon
        dN = N(full_on) - N(full_off)
        gate[L] = {"alpha": al, "abs_share": float(dN.norm()) / D0,
                   "target": tc.S0 / 2 ** tc.K_OF[L]}
    print("D0", D0, "gate", gate, flush=True)

    res = {"D0": D0, "gate": gate, "off": a.off, "off_meta_sha": meta["array_sha256"], "T": meta["T"], "pairs": {}}
    if not a.skip_gap:
        res["b_parent"] = B_PARENT
        bs_ = solve_b(tail, w_out, Zoff, tr, xs)
        res["b_solved_off_train"] = bs_
        bb = {"solved": bs_, "parent": B_PARENT}
        p_off = {f"{k}_{bn}": lse_px(tail, w_out, Zoff, idx, bv, xs) for bn, bv in bb.items()
                 for k, idx in (("dev", dv), ("test", te))}
        res["px_off"] = {k: float(v.mean()) for k, v in p_off.items()}
    for on in a.on:
        m2 = json.load(open(Path(on) / "meta.json"))
        assert m2["prompt_ids"] == meta["prompt_ids"] and m2["T"] == meta["T"]
        Zon = Rows(Path(on) / "eager_rec_tail.npy")[range(meta["N"])]
        diff_rows = (Zon != Zoff).any(-1)  # [N, T]
        first_diff = diff_rows.float().argmax(1)
        rows_any = diff_rows.any(0).nonzero().flatten().tolist()
        A, R, AA, AR, prof = [], [], [], [], []
        Dsum = torch.zeros(meta["T"], Zoff.shape[-1], dtype=torch.float64)
        Dsq = torch.zeros(meta["T"], dtype=torch.float64)
        DNsum = torch.zeros(meta["T"], Zoff.shape[-1], dtype=torch.float64)
        DNsq = torch.zeros(meta["T"], dtype=torch.float64)
        for p in range(meta["N"]):
            no, nn = N(Zoff[p]), N(Zon[p])
            dN = nn - no
            dr = diff_rows[p]
            A.append(float(dN.norm()) / D0)
            R.append(float(dN.norm() / no[dr].norm()))
            AA.append(float(dN[-1].norm()) / D0)
            AR.append(float(dN[-1].norm() / no[-1].norm()))
            prof.append((dN.pow(2).sum(-1)).numpy())
            if p in set(tr):
                d = Zon[p].double() - Zoff[p].double()
                Dsum += d
                Dsq += d.pow(2).sum(-1)
                DNsum += dN
                DNsq += dN.pow(2).sum(-1)
        A, R, AA, AR, prof = map(np.array, (A, R, AA, AR, prof))
        n = len(tr)
        mean_frac_h = float((Dsum.pow(2).sum() / n) / Dsq.sum())     # share of sum ||Delta_p||^2 in the train mean
        mean_frac_N = float((DNsum.pow(2).sum() / n) / DNsq.sum())
        mean_frac_rows_N = ((DNsum.pow(2).sum(-1) / n) / DNsq.clamp(min=1e-30)).tolist()
        pr = prof[tr].mean(0)
        agg = lambda v, idx: {"mean": float(v[idx].mean()), "median": float(np.median(v[idx])),
                              "min": float(v[idx].min()), "max": float(v[idx].max())}
        r = {"first_diff_row": sorted(set(first_diff.tolist())), "rows_with_diff": rows_any,
             "abs": {"train": agg(A, tr), "dev": agg(A, dv)}, "rms": {"train": agg(R, tr), "dev": agg(R, dv)},
             "ans_abs": {"train": agg(AA, tr), "dev": agg(AA, dv)}, "ans_rel": {"train": agg(AR, tr), "dev": agg(AR, dv)},
             "profile_dN2_train_mean": pr.tolist(), "profile_frac": (pr / pr.sum()).tolist(),
             "mean_vs_residual": {"frac_h": mean_frac_h, "frac_N": mean_frac_N, "frac_N_per_row": mean_frac_rows_N},
             "on_meta_sha": m2["array_sha256"]}
        if not a.skip_gap:
            pon = {f"{k}_{bn}": lse_px(tail, w_out, Zon, idx, bv, xs) for bn, bv in bb.items()
                   for k, idx in (("dev", dv), ("test", te))}
            r["px_on"] = {k: float(v.mean()) for k, v in pon.items()}
            r["gap0"] = {k: float((p_off[k] - pon[k]).mean()) for k in pon}
        res["pairs"][on] = r
        print(on, json.dumps({k: r[k] for k in ("first_diff_row", "abs", "rms", "ans_rel", "mean_vs_residual")
                              if k != "mean_vs_residual"}), r.get("gap0"), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
