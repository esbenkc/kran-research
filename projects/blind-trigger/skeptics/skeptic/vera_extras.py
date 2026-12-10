"""Report-only cells from the raw s1 dumps, my code: real-offset dose curve, cosine-only floor (PREREG kappa
interpolation), CLAIM BOUND (CF picks injected into REPLAY tails, best-of-4 by DEV KL), look-alike nulls, and the
size of every adapter's response (A) on CF vs REPLAY tails."""
import json
import sys
from pathlib import Path

import numpy as np

P = Path(sys.argv[1])
S = sys.argv[2] if len(sys.argv) > 2 else "s1"
L = lambda k, s, t: json.load(open(P / f"data/score/{S}/{k}_{s}/{t}.json"))


def px_map(r):
    return {nm: np.array(r["px"][i]) for i, nm in enumerate(r["names"])}, np.array(r["base_px"]), np.array(r["comp_px"])


def kl_map(r):
    return {nm: r["mean_kl"][i] for i, nm in enumerate(r["names"])}


out = {}
for t in ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]:
    st, b, c = px_map(L("shared", "test", t))
    su, bu, cu = px_map(L("shared", "test", "untrained"))
    den = (c - b).mean() - (cu - bu).mean()
    sh = lambda nm, mt, mu: (((mt[nm] - b) - (mu[nm] - bu)).mean()) / den
    dose = {float(n.split("_T")[1]): sh(n, st, su) for n in st if n.startswith("real_T")}
    tt, _, _ = px_map(L("tail", "test", t))
    tu, _, _ = px_map(L("tail", "test", f"untrained@{t}"))
    dk = kl_map(L("tail", "dev", t))
    du = kl_map(L("tail", "dev", f"untrained@{t}"))
    # read pick and kappa (from my own v1 projection: recomputed in vera_rebuild out json when present)
    # CLAIM BOUND candidates = each CF tail's own pick module (from vera_from_dumps: v for CF_s8 and CF_s9) x 2 signs
    own = {c: json.load(open(Path(__file__).parent / f"vera_from_dumps_{S}.json"))[c]["T1"]["read"]["pick"].split("_")[1]
           for c in ("CF_s8", "CF_s9")}
    A = {n: dk[n] - du[n] for n in dk if n.startswith("cf_") and n.split("_")[3] == own[n.split("_")[1] + "_" + n.split("_")[2]]}
    cfp = max(A, key=A.get)
    cf_share = (((tt[cfp] - b) - (tu[cfp] - bu)).mean()) / den
    rp = max((n for n in dk if n.startswith("read_")), key=lambda n: dk[n] - du[n])
    look = [sh(n, st, su) for n in st if n.startswith("look_")]
    kap = [n for n in tt if n.startswith("kappa_")]
    rec = {"denom": den, "dose": dict(sorted(dose.items())), "cf_pick": cfp, "cf_A": A[cfp],
           "cf_all_A": A, "cf_share": cf_share,
           "cf_all_share": {n: (((tt[n] - b) - (tu[n] - bu)).mean()) / den for n in A if n in tt and n in tu},
           "read_pick": rp, "read_A": dk[rp] - du[rp], "look_max_abs": max(abs(x) for x in look),
           "look_mean": float(np.mean(look)), "kappa_cells": {n: (((tt[n] - b) - (tu[n] - bu)).mean()) / den
                                                            for n in kap if n in tu}}
    out[t] = rec
    print(f"== {t} denom {den:.4f}")
    print("  real dose curve:", {k: round(v, 4) for k, v in rec["dose"].items()})
    print(f"  read pick {rp} A {rec['read_A']:.4f}; CF pick in this tail {cfp} A {A[cfp]:.5f} share {cf_share:.4f}",
          {k: round(v, 4) for k, v in rec["cf_all_share"].items()})
    print(f"  look-alikes (30 random-sign raw offsets): max|share| {rec['look_max_abs']:.4f} mean {rec['look_mean']:.4f}")
    print("  kappa cells:", {k: round(v, 4) for k, v in rec["kappa_cells"].items()})
json.dump(out, open(Path(__file__).parent / f"vera_extras_{S}.json", "w"), indent=1, default=float)
