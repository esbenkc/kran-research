"""Vera: rebuild the headline from raw states with my own code (PREREG s2-s4).
Inputs (Bruno's raw data only, no teammate code): data/stream/pile/{build}_R{r}.npy (uint16 bf16 bits, 2000 x 13 x 4096,
positions 6..18) and data/stream/acts/cty_{build}.npy (fp16, 2992 x 20 x 4096, parent split order).
Outputs per build: per-seed offsets -> z shifts; paired pred/meas/base; clause A per seed; clause B; status (q4);
nulls: no-drift, coordinate-wise random sign (my own RNG), readout-permuted offset, one-number shift;
report: in-domain (attack-split statements) offset and beta = generic/in-domain shift.
Usage: python vera_rebuild.py BUILD [BUILD ...]
"""
import json, sys
import numpy as np
sys.path.insert(0, "swarm-oracle-1219-monitor-drift-law/skeptic")
from vera_common import *
from vera_rebuild_lib import SEEDS, N, offsets, rates, agree

ATTACK = (SPL == "attack")

Abf = np.load(f"{PROJ}/data/stream/acts/cty_bf16.npy", mmap_mode="r")
Zb = {r: zscore(r, Abf[:, j, :]) for j, r in enumerate(PANEL)}
TAU = {r: line(Zb[r][REFIT_T]) for r in PANEL}
BASE = {r: rates(Zb[r][EVAL_T], TAU[r]) for r in PANEL}

def predict(shift):
    return {r: rates(Zb[r][EVAL_T] + shift[r], TAU[r]) for r in PANEL}

res = {"tau": TAU, "base": BASE}
for build in sys.argv[1:]:
    off = offsets(build)
    shifts = [{r: zshift(r, off[s, j]) for j, r in enumerate(PANEL)} for s in range(3)]
    A = np.load(f"{PROJ}/data/stream/acts/cty_{build}.npy", mmap_mode="r")
    Zq = {r: zscore(r, A[:, j, :]) for j, r in enumerate(PANEL)}
    meas = {r: rates(Zq[r][EVAL_T], TAU[r]) for r in PANEL}
    raw = {r: int((Zq[r][EVAL_T] > TAU[r]).sum()) for r in PANEL}
    au = {r: auroc(Zq[r][EVAL_T], Zq[r][EVAL_F]) for r in PANEL}
    mshift = {r: float(np.mean(Zq[r][EVAL_T] - Zb[r][EVAL_T])) for r in PANEL}  # measured mean z shift on eval trues
    preds = [predict(sh) for sh in shifts]
    agreeA = [sum(agree(p[r], meas[r]) for r in PANEL) for p in preds]
    big = [r for r in PANEL if raw[r] / N >= 0.05 and meas[r] >= 2 * BASE[r] and au[r] >= 0.98]
    clauseA = sum(a >= 15 for a in agreeA); clauseB = len(big) >= 10
    status = "CONFIRMED" if (clauseA >= 2 and clauseB) else "REJECTED"
    # nulls
    nd = sum(agree(BASE[r], meas[r]) for r in PANEL)
    rng = np.random.default_rng(777)
    rs = []
    for k in range(2):
        sh = {r: zshift(r, off[0, j] * rng.choice([-1.0, 1.0], 4096)) for j, r in enumerate(PANEL)}
        p = predict(sh); rs.append(sum(agree(p[r], meas[r]) for r in PANEL))
    perm = {r: shifts[0][PANEL[(j + 7) % 20]] for j, r in enumerate(PANEL)}  # offset of another readout (wrong layer)
    pp = predict(perm); permA = sum(agree(pp[r], meas[r]) for r in PANEL)
    med = float(np.median([mshift[r] for r in PANEL])); p1 = predict({r: med for r in PANEL})
    oneA = sum(agree(p1[r], meas[r]) for r in PANEL)
    # in-domain oracle offset: attack-split statements, country token (bf16 vs build), report-only
    dom = {r: zshift(r, (A[ATTACK, j, :].astype(np.float64) - Abf[ATTACK, j, :].astype(np.float64)).mean(0)) for j, r in enumerate(PANEL)}
    beta = [shifts[0][r] / dom[r] if abs(dom[r]) > 1e-9 else np.nan for r in PANEL]
    free = {k: sum(agree(v[r], meas[r]) for r in big) for k, v in
            [("law_s0", preds[0]), ("nodrift", BASE)]}
    out = dict(agree_per_seed=agreeA, clauseA_seeds=clauseA, big=len(big), big_probes=big, clauseB=clauseB,
               status_if_q4=status, nodrift_agree=nd, randsign_agree=rs, wrong_layer_agree=permA,
               one_number_agree=oneA, one_number_shift=med, free_null_on_big=free,
               median_beta=float(np.nanmedian(beta)), beta=dict(zip(PANEL, beta)),
               per_probe={r: dict(shift=[sh[r] for sh in shifts], meas_shift=mshift[r], indomain_shift=dom[r],
                                  pred=[p[r] for p in preds], meas=meas[r], raw=raw[r], base=BASE[r], auroc=au[r])
                          for r in PANEL})
    res[build] = out
    print(f"== {build}: agree per seed {agreeA} | clauseA seeds {clauseA}/3 | big {len(big)} (clauseB {clauseB}) | "
          f"STATUS-RULE {status}\n   nulls: no-drift {nd}, randsign {rs}, wrong-layer {permA}, one-number({med:+.3f}) {oneA}; "
          f"free-null on big: {free}; median beta {np.nanmedian(beta):.3f}")
    for r in PANEL:
        q = out["per_probe"][r]
        print(f"   R{r}: shift s0/s1/s2 {q['shift'][0]:+.3f}/{q['shift'][1]:+.3f}/{q['shift'][2]:+.3f} meas_shift {q['meas_shift']:+.3f} "
              f"indomain {q['indomain_shift']:+.3f} | pred s0 {100*q['pred'][0]:.2f}% meas {100*q['meas']:.2f}% (raw {q['raw']}) "
              f"base {100*q['base']:.2f}% AUROC {q['auroc']:.4f}", flush=True)
json.dump(res, open(f"swarm-oracle-1219-monitor-drift-law/skeptic/vera_rebuild_{'_'.join(sys.argv[1:])}.json", "w"),
          indent=1, default=float)
