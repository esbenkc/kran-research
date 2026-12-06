"""Vera: false-REJECT of Kasper's evidence-of-absence clause (#35668 (i)) on the SIM25 worlds (vera_sim25_lib).
Per seed: pass = gate passes and placebo does not (PREREG 2(5)); absent_q = -z_B < q-quantile of {-z_i: i in C}.
REJECTED(i) = valid 4, pass <= 1, and absent in >= 3 seeds. Seeds independent, birth at the same grid position.
Reports P(REJECTED) under a real k-sd drop (false REJECT) and under the null k = 0 (power of the No)."""
import numpy as np, json, math
import vera_sim25_lib as S
def stats(dF, dP, B):
    others = [i for i in range(1, S.n) if i != B]
    sB, so = S.sB_B(dF, S.dL, B)
    gate = len(so) >= 19 and dF[B] < 0 and -sB >= 2*np.percentile(-so, 95) and sB < so.min()
    passed = gate and not S.ok(S.sB_B, dP, S.dL, B)
    return passed, -sB, np.percentile(-so, 50), np.percentile(-so, 75)
out = {}
for model in ["inc", "t3"]:
    for k in [0, 3, 5]:
        rows = {}
        for B in range(1, S.n):
            r = np.array([stats(*S.draw(B, k, 0.8, model, False), B) for _ in range(200)], dtype=float)
            a = r[:, 0].mean()
            res = {"pass": round(a, 3)}
            for qn, col in [("q50", 2), ("q75", 3)]:
                b = (r[:, 1] < r[:, col]).mean()
                # outcomes per seed: pass (a), absent (b, exclusive with pass), other; REJ = >=3 absent (then pass <= 1)
                res[f"absent_{qn}"] = round(b, 3)
                res[f"P_REJ_{qn}"] = round(b**4 + 4*b**3*(1-b), 4)
            rows[int(S.grid[B])] = res
        out[f"{model}|k{k}"] = rows
        for qn in ["q50", "q75"]:
            v = np.array([x[f"P_REJ_{qn}"] for x in rows.values()])
            print(model, "k", k, qn, "P(REJECTED) mean %.3f min %.3f max %.3f" % (v.mean(), v.min(), v.max()), flush=True)
json.dump(out, open("vera_reject_power.json", "w"), indent=1)
