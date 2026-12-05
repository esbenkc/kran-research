"""Vera: rebuild the main LLC sweep result from the raw per-step SGLD losses (data/llc/main/<idx>.json),
the eval files (data/evals/ckpt/<idx>.json: loss on batch 0, weight norm) and E from my own vera_evals.json.

Frozen rule (PREREG 2(5)-(6)); even sub-grid rule (Felix #35133) used only if odd indices are missing.
Also my null tests: per-chain hit counts, event-shift null (all placements of |E| events), and the loss rival.
"""
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from vera_hits import top_k_nms, hits

P = Path("/Users/esben/work/theory-1201-olmicro-llc-stages/kran-research/projects/olmicro-llc-stages")
NB = 512 / math.log(512)


def walk_stats(w):
    L = np.asarray(w["losses"], float)
    assert len(L) == w["steps"] == 300
    L0 = w["L0"]
    kept = L[w["burn"]:]
    lam = NB * (kept.mean() - L0)
    half = len(kept) // 2
    h1 = NB * (kept[:half].mean() - L0)
    h2 = NB * (kept[half:].mean() - L0)
    return lam, abs(h2 - h1) / abs(lam), h1, h2


def exact_tail(positions, events_pos, window):
    """P(H_null >= h) over all valid 3-sets of positions with gap >= 2."""
    cnt = np.zeros(4)
    for c in combinations(positions, 3):
        if c[1] - c[0] >= 2 and c[2] - c[1] >= 2:
            cnt[sum(any(abs(p - e) <= window for e in events_pos) for p in c)] += 1
    pmf = cnt / cnt.sum()
    return np.cumsum(pmf[::-1])[::-1], pmf


def main():
    llc_files = {int(p.stem): p for p in (P / "data/llc/main").glob("*.json")}
    ev_files = {int(p.stem): p for p in (P / "data/evals/ckpt").glob("*.json")}
    E = json.load(open(HERE / "vera_evals.json"))["E"]
    idx = sorted(i for i in llc_files if i <= 38)
    full = idx == list(range(39))
    even = all(i in llc_files for i in range(0, 39, 2))
    print(f"LLC indices present: {len(idx)} ({'FULL' if full else 'EVEN sub-grid' if even else 'INCOMPLETE'}); E = {E}")
    chains, mism, gaps, L0s = {}, 0.0, [], {}
    for i in idx:
        d = json.load(open(llc_files[i]))
        st = [walk_stats(w) for w in d["walks"]]
        chains[i] = np.array([s[0] for s in st])
        gaps += [s[1] for s in st]
        mism = max(mism, float(np.max(np.abs(chains[i] - np.asarray(d["lambda"])))))
        L0s[i] = d["L0_full"]
    print(f"max |my lambda - stored| = {mism:.2e}; walks settled (gap <= 2%): {sum(g <= 0.02 for g in gaps)}/{len(gaps)}; "
          f"median halves gap {np.median(gaps):.3f}")
    nch = {i: len(c) for i, c in chains.items()}
    print("chains per index:", sorted(set(nch.values())))
    grid = list(range(39)) if full else list(range(0, 39, 2))
    if not full and not even:
        print("incomplete grid; stopping")
        return
    lam_bar = np.array([chains[i].mean() for i in grid])
    loss = np.array([json.load(open(ev_files[i]))["loss_batch0"] for i in grid])
    loss_llcfile = np.array([L0s[i] for i in grid])
    print(f"loss rival: eval-file loss_batch0 vs LLC-file L0: max diff {np.max(np.abs(loss - loss_llcfile)):.2e}")
    wn = np.array([json.load(open(ev_files[i]))["wnorm_tail"] for i in grid])
    # positions on this grid
    if full:
        pos = list(range(1, 38)); ev_pos = E; window = 1
    else:
        pos = list(range(1, 19)); ev_pos = [e / 2 for e in E]; window = 1
    tail, pmf = exact_tail(pos, ev_pos, window)
    pass_h = next((h for h in range(4) if tail[h] < 0.05), None)
    print(f"exact null on {len(pos)} positions: P(H=h) {np.round(pmf, 4)}  P(H>=h) {np.round(tail, 4)}  pass at h >= {pass_h}")

    def score(y, name):
        cp = top_k_nms(y, 3, 1)  # indices into the grid array (j)
        h = sum(any(abs(c - e) <= window for e in ev_pos) for c in cp)
        steps = [grid[c] * 1000 for c in cp]
        print(f"  {name:12s} change points j={cp} steps={steps} hits={h} p={tail[h]:.4f}")
        return cp, h

    print("scores:")
    cp_l, H_llc = score(lam_bar, "LLC mean")
    cp_s, H_loss = score(loss, "loss")
    cp_w, H_w = score(wn, "weight norm")
    per_chain = []
    for k in range(3):
        y = np.array([chains[i][k] for i in grid])
        per_chain.append(score(y, f"chain {k}")[1])
    m = np.mean(per_chain)
    s = np.std(per_chain, ddof=1)
    tq = 4.302653  # t_{0.975, df 2}
    print(f"seed-level H_LLC per chain {per_chain}: mean {m:.2f} [{m - tq*s/np.sqrt(3):.2f}, {m + tq*s/np.sqrt(3):.2f}] (t-interval, 3 chain seeds)")
    # sigma for the power sim
    sds1 = np.array([np.std(chains[i], ddof=1) for i in grid[1:-1]])
    sds0 = np.array([np.std(chains[i], ddof=0) for i in grid[1:-1]])
    sig1 = np.sqrt(np.mean(sds1 ** 2)) / np.sqrt(3)
    sig0 = np.sqrt(np.mean(sds0 ** 2)) / np.sqrt(3)
    rise = lam_bar[-1] - lam_bar[0]
    print(f"power-sim inputs: sigma (ddof=1) {sig1:.4f}, (ddof=0) {sig0:.4f}; rise lambda_bar(end)-lambda_bar(0) = {rise:.4f}")
    # my null: event-shift null for the LLC change points (all placements of |E| distinct events on 1..36 full-grid)
    if E:
        k = len(E)
        allE = list(combinations(range(1, 37), k)) if k <= 4 else None
        if allE:
            hs = []
            for EE in allE:
                ep = list(EE) if full else [e / 2 for e in EE]
                hs.append(sum(any(abs(c - e) <= window for e in ep) for c in cp_l))
            hs = np.array(hs)
            print(f"event-shift null ({len(allE)} placements of {k} events): P(H >= {H_llc}) = {np.mean(hs >= H_llc):.4f}")
    # sharpness rival row: data/sharpness/<idx>.json (key h_max), else data/**/hmax*.json per_index
    hm = {}
    for f in (P / "data/sharpness").glob("*.json"):
        try:
            hm[int(f.stem)] = float(json.load(open(f))["h_max"])
        except Exception as e:  # noqa
            print("  sharpness file unreadable:", f.name, repr(e))
    for f in (P / "data").rglob("hmax*.json"):
        try:
            dd = json.load(open(f))
        except Exception:
            continue
        for k, v in (dd.get("per_index") or {}).items():
            if isinstance(v, dict) and "h_max" in v:
                hm.setdefault(int(k), float(v["h_max"]))
    H_h = None
    if all(i in hm for i in grid):
        hcurve = np.array([hm[i] for i in grid])
        cp_h, H_h = score(hcurve, "sharpness")
        r_lev = float(np.corrcoef(lam_bar, hcurve)[0, 1])
        r_dif = float(np.corrcoef(np.diff(lam_bar), np.diff(hcurve))[0, 1])
        # permutation null for the change correlation (shuffle the order of the sharpness changes)
        rng = np.random.default_rng(0)
        dl, dh = np.diff(lam_bar), np.diff(hcurve)
        perm = np.array([np.corrcoef(dl, rng.permutation(dh))[0, 1] for _ in range(10000)])
        print(f"  sharpness: r(levels) {r_lev:.3f}, r(first differences, {len(dl)} pairs) {r_dif:.3f}, "
              f"permutation p(r_dif >= obs) {np.mean(perm >= r_dif):.4f}; shared change points LLC/sharpness: {sorted(set(cp_l) & set(cp_h))}")
    else:
        print(f"  sharpness row: h_max present at {sorted(hm)} only; not scored")
    status_p = tail[H_llc]
    print(f"\nRESULT: H_LLC={H_llc} (p={status_p:.4f}), H_loss={H_loss}, H_wnorm={H_w}; "
          f"p<0.05: {status_p < 0.05}; H_LLC > H_loss: {H_llc > H_loss}")
    out = dict(grid=grid, full=full, E=E, lam_bar=lam_bar.tolist(), chains={i: chains[i].tolist() for i in grid},
               loss=loss.tolist(), wnorm=wn.tolist(), cp_llc=cp_l, cp_loss=cp_s, cp_wnorm=cp_w, H_llc=H_llc,
               H_loss=H_loss, H_wnorm=H_w, p=float(status_p), per_chain=per_chain, sigma_ddof1=sig1, sigma_ddof0=sig0,
               rise=float(rise), null_pmf=pmf.tolist(), gaps=gaps)
    json.dump(out, open(HERE / "vera_sweep.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
