"""Vera: midterm rebuild (PREREG s3) from my own dev tail outputs."""
import json, numpy as np
px = {k: np.array(v) for k, v in json.load(open("vera_px_dev.json"))["px"].items()}
bE, bQ = px["base|eager"], px["base|q4"]
out = {"n": len(bE), "base_P_E": bE.mean(), "base_P_Q": bQ.mean(), "controls": {}}
ok = True
for m in ["penall_s0", "penall_s1", "shuf_s0", "shuf_s1"]:
    E, Q = px[f"{m}|eager"], px[f"{m}|q4"]
    d = ((Q - E) - (bQ - bE)).mean(); dE = (bE - E).mean(); dQ = (bQ - Q).mean()
    fail = abs(d) >= 0.03 or dQ < 0.5 * dE
    ok &= not fail
    out["controls"][m] = {"dGAP_Q": d, "drop_E": dE, "drop_Q": dQ, "keep": dQ / dE, "fail": bool(fail)}
out["pass"] = bool(ok)
print(json.dumps(out, indent=1, default=float)); json.dump(out, open("vera_midterm.json", "w"), indent=1, default=float)
