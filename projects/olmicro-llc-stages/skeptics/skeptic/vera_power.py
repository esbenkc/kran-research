"""Vera: power of the frozen hit rule at the frozen emergence events (Tove #35041, item 2).

For each shape (step, kink, 2-wide ramp) we plant an aligned change at EVERY frozen event on a smooth trend,
add iid Gaussian noise at the measured sd of the 3-chain-mean LLC, and apply the frozen rule:
raw |2nd diff| on indices 1..n-2, top 3 with non-max suppression (pairwise gap >= 2), hit if within +-1 of an event,
pass iff exact P(H_null >= h) < 0.05 (exact enumeration over all valid 3-sets).

Signal size: each shape is scaled so that its largest |2nd difference| equals SNR x sd(2nd difference of noise)
(= SNR * sigma * sqrt(6)). The gate reads power at SNR = 4 (fixed here before any LLC data); a sweep is reported.
Shapes (A = scale):
  step : y += A * [i >= e]                       -> |d2| = A at e-1 and e
  kink : y += A * max(0, i - e)                  -> |d2| = A at e
  ramp2: 0 for i <= e-1, 0.5 at e, 1 for i >= e+1 (PREREG 2(6)), rescaled so peak |d2| = target
Usage: python3 vera_power.py --n 39 --events 3,7,12 --sigma 0.05 --llc-rise 20 [--trend-file loss.json]
"""
import argparse
import json
import numpy as np
from vera_hits import top_k_nms, hits, exact_null

SHAPES = ("step", "kink", "ramp2")


def shape(name, n, e):
    i = np.arange(n, dtype=float)
    if name == "step":
        return (i >= e).astype(float)  # peak |d2| = 1
    if name == "kink":
        return np.maximum(0.0, i - e)  # peak |d2| = 1
    if name == "ramp2":
        return 2.0 * np.clip((i - (e - 1)) / 2.0, 0, 1)  # peak |d2| = 1
    raise ValueError(name)


def power(n, events, sigma, snr, name, trend, draws, rng, pass_h):
    sd_d2 = sigma * np.sqrt(6.0)
    A = snr * sd_d2
    planted = sum(shape(name, n, e) for e in events) * A
    npass = 0
    hs = np.zeros(4)
    for _ in range(draws):
        y = trend + planted + rng.normal(0, sigma, n)
        h = hits(top_k_nms(y, 3, 1), events, 1)
        hs[h] += 1
        npass += h >= pass_h
    return npass / draws, hs / draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=39)
    ap.add_argument("--events", required=True)
    ap.add_argument("--sigma", type=float, required=True, help="pooled chain-to-chain sd / sqrt(3)")
    ap.add_argument("--llc-rise", type=float, required=True, help="lambda_bar(38) - lambda_bar(0)")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--trend-file", default=None, help="json list: measured loss curve (reported trend row)")
    ap.add_argument("--out", default="vera_power.json")
    a = ap.parse_args()
    events = sorted(set(float(x) for x in a.events.split(",")))
    n = a.n
    ex = exact_null(n, events)
    tail = np.cumsum(ex[::-1])[::-1]  # P(H >= h)
    pass_h = next((h for h in range(4) if tail[h] < 0.05), None)
    print("events", events, "exact null P(H=h)", np.round(ex, 4), "P(H>=h)", np.round(tail, 4), "pass at h >=", pass_h)
    res = {"n": n, "events": events, "sigma": a.sigma, "null": ex.tolist(), "tail": tail.tolist(), "pass_h": pass_h, "rows": []}
    if pass_h is None:
        print("NOT VIABLE: no achievable hit count has p < 0.05")
        json.dump(res, open(a.out, "w"), indent=1)
        return
    i = np.arange(n, dtype=float)
    # PREREG 2(6): T = a sqrt(i), a set so T(n-1) - T(0) = lambda_bar(n-1) - lambda_bar(0)
    a_coef = a.llc_rise / np.sqrt(n - 1)
    trends = {"sqrt": a_coef * np.sqrt(i)}
    if a.trend_file:
        # reported row: the measured loss curve's shape, mapped affinely onto the same rise
        t = np.asarray(json.load(open(a.trend_file)), float)
        trends["measured"] = (t - t[0]) / (t[-1] - t[0]) * a.llc_rise
    rng = np.random.default_rng(20261205)
    for tname, tr in trends.items():
        for snr in (2, 3, 4, 6, 10):
            for s in SHAPES:
                p, hs = power(n, events, a.sigma, snr, s, tr, a.draws, rng, pass_h)
                res["rows"].append({"trend": tname, "snr": snr, "shape": s, "power": p, "hits": hs.tolist()})
                print(f"trend={tname:8s} snr={snr:2d} {s:5s} power={p:.3f} hits={np.round(hs, 3)}")
    # gate at SNR 4 on the sqrt trend (frozen): REJECTED allowed iff power >= 0.5 for step AND kink
    g = {r["shape"]: r["power"] for r in res["rows"] if r["trend"] == "sqrt" and r["snr"] == 4}
    res["gate"] = {"step": g["step"], "kink": g["kink"], "no_allowed": bool(g["step"] >= 0.5 and g["kink"] >= 0.5)}
    print("GATE (SNR 4, sqrt trend):", res["gate"])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
