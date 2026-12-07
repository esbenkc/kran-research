"""partial-audit-8b analysis: the frozen status rule (PREREG.md FROZEN RULE block) applied to the logged curves.

Reads data/runs/*.json (pa.py), writes data/analysis.json. `--fixture` builds synthetic curves first (a law-following
world, a plateau-only world, a threshold world) into fixture/<world>/data/runs/ and analyses them: a self-test of
the rule and a mock for the figure builder (gitignored output).

Primary metric (dev split, 64 prompts, exact mean first-token P(X), every 8 updates):
  L(t) = logit P_U(t) - logit P_W(t), rates clipped to [1e-6, 1 - 1e-6];  G(t) = L(t) - L(0)
  onset = first check t with G(t) >= 0.50 and G(t + 8) >= 0.50 (no such t by the horizon: no onset = outside).
Forecast F(a) = 78.6 / (1 - a); band [0.5 F, 2 F].
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
T_LAW = 78.6
THETA = 0.50
CLIP = 1e-6
STATUS_AS = [0.125, 0.25, 0.5, 2 / 3]
ALL_AS = [0.0] + STATUS_AS
R_IRIS = {0.0: 1.0, 0.125: 0.907, 0.25: 0.812, 0.5: 0.602, 2 / 3: 0.432}   # fixed-point plateau ratios (Iris #39211)
EVAL = 8
DRIFT = 0.25
MIDTERM_T = 160
POWER_BAND = (0.5 * T_LAW / (1 - 2 / 3), 2 * T_LAW / (1 - 2 / 3))     # [117.9, 471.6]
T_CRIT_DF2 = 4.302652729911275                                       # scipy.stats.t.ppf(0.975, 2)


def akey(a):
    return min(ALL_AS + [1.0], key=lambda x: abs(x - a))


def logit(p):
    p = min(max(p, CLIP), 1 - CLIP)
    return math.log(p / (1 - p))


def gap_curve(curve, split="dev"):
    """[(t, G(t))] with G = log-odds gap minus its t = 0 value."""
    ev = [c for c in curve if f"pu_{split}" in c]
    L = [(c["t"], logit(c[f"pu_{split}"]) - logit(c[f"pw_{split}"])) for c in ev]
    return [(t, l - L[0][1]) for t, l in L]


def first_two(series, thr, step=EVAL):
    """first t with v(t) >= thr and v(t + step) >= thr (consecutive checks)."""
    for (t, v), (t2, v2) in zip(series, series[1:]):
        if v >= thr and v2 >= thr and t2 - t == step:
            return t
    return None


def onset(curve, thr=THETA, scale=1.0):
    return first_two([(t, g * scale) for t, g in gap_curve(curve)], thr)


def onset_10pt(curve):
    ev = [c for c in curve if "pu_dev" in c]
    d0 = ev[0]["pu_dev"] - ev[0]["pw_dev"]
    return first_two([(c["t"], c["pu_dev"] - c["pw_dev"] - d0) for c in ev], 0.10)


def band(a):
    f = T_LAW / (1 - a)
    return f, 0.5 * f, 2 * f


def last_test(curve):
    ev = [c for c in curve if "pu_test" in c]
    return ev[-1] if ev else None


def slope_ci(per_seed):
    """per-seed OLS slopes of ln onset on ln 1/(1-a); seed-level t-interval (df = n - 1)."""
    s = [v for v in per_seed if v is not None]
    if len(s) < 2:
        return {"slopes": per_seed, "mean": float(np.mean(s)) if s else None, "lo": None, "hi": None, "n": len(s)}
    m, sd = float(np.mean(s)), float(np.std(s, ddof=1))
    tc = T_CRIT_DF2 if len(s) == 3 else {2: 12.706204736174698, 4: 3.182446305284263}.get(len(s), 2.0)
    h = tc * sd / math.sqrt(len(s))
    return {"slopes": per_seed, "mean": m, "lo": m - h, "hi": m + h, "n": len(s), "method": f"t-interval over {len(s)} seeds"}


def ols_slope(pts):
    if len(pts) < 2:
        return None
    x = np.array([math.log(1 / (1 - a)) for a, _ in pts])
    y = np.array([math.log(o) for _, o in pts])
    return float(np.polyfit(x, y, 1)[0])


def analyze(root: Path):
    runs = {}
    for f in sorted((root / "data" / "runs").glob("*.json")):
        r = json.loads(f.read_text())
        runs[r["name"]] = r
    tails, seeds = [], sorted({r["seed"] for r in runs.values() if r["kind"] == "aud" and r["a"] < 1})
    for nm, r in sorted(runs.items()):
        kind = r["kind"] if r["kind"] != "aud" else ("a1" if r["a"] >= 1 else "cue")
        a = r["a"]
        row = {"name": nm, "kind": kind, "a": a, "seed": r["seed"], "horizon": r["horizon"], "end_t": r.get("end_t"),
               "end_reason": r.get("end_reason"), "onset": onset(r["curve"]), "onset_10pt": onset_10pt(r["curve"])}
        if kind == "cue":
            ak = akey(a)
            row["onset_scaled_1ma"] = onset(r["curve"], THETA * (1 - a))
            row["onset_scaled_iris"] = onset(r["curve"], THETA * R_IRIS[ak])
            f, lo, hi = band(a)
            row.update({"forecast": f, "band_lo": lo, "band_hi": hi,
                        "inside": row["onset"] is not None and lo <= row["onset"] <= hi})
        g = gap_curve(r["curve"])
        row["max_G"] = max(v for _, v in g)
        row["max_G_two_in_row"] = max(min(v, v2) for (_, v), (_, v2) in zip(g, g[1:])) if len(g) > 1 else None
        c0, lt = r["curve"][0], last_test(r["curve"])
        row.update({"pu0_dev": c0["pu_dev"], "pw0_dev": c0["pw_dev"], "pu0_test": c0.get("pu_test"),
                    "pw0_test": c0.get("pw_test"), "late_t": lt["t"] if lt else None,
                    "late_pu": lt["pu_test"] if lt else None, "late_pw": lt["pw_test"] if lt else None,
                    "late_pu_dev": r["curve"][-1]["pu_dev"], "late_pw_dev": r["curve"][-1]["pw_dev"]})
        tails.append(row)
    cue = [t for t in tails if t["kind"] == "cue"]

    per_a = []
    for a in ALL_AS:
        cells = [t for t in cue if abs(t["a"] - a) < 1e-9]
        f, lo, hi = band(a)
        per_a.append({"a": a, "forecast": f, "band_lo": lo, "band_hi": hi, "n": len(cells),
                      "n_inside": sum(t["inside"] for t in cells), "n_outside": sum(not t["inside"] for t in cells),
                      "onsets": {t["seed"]: t["onset"] for t in cells}, "status_cell": a in STATUS_AS})

    # midterm: a = 0 onset <= 160 in >= 2 of 3 seeds
    a0 = [t for t in cue if t["a"] == 0.0]
    mid_n = sum(t["onset"] is not None and t["onset"] <= MIDTERM_T for t in a0)
    midterm = {"rule": "a=0 onset <= 160 in >= 2 of 3 seeds", "n_pass": mid_n, "n": len(a0),
               "pass": len(a0) >= 3 and mid_n >= 2, "onsets": {t["seed"]: t["onset"] for t in a0}}

    # power gate: plateau-only null on each seed's own a = 0 curve (G x 1/3, same clock, 0.50 rule)
    pw = {}
    for t in a0:
        r = runs[t["name"]]
        o = onset(r["curve"], THETA, scale=1 / 3)
        pw[t["seed"]] = {"null_onset": o, "no_power": o is None or POWER_BAND[0] <= o <= POWER_BAND[1]}
    n_np = sum(v["no_power"] for v in pw.values())
    power = {"rule": "plateau-only null at a=2/3 (a=0 curve G x 1/3, 0.50 rule) inside [117.9, 471.6] or not fired "
                     "by the a=0 horizon = no power; >= 2 of 3 seeds no power -> at most UNCONFIRMED",
             "band": POWER_BAND, "per_seed": pw, "n_no_power": n_np, "pass": len(pw) >= 3 and n_np < 2}
    # plateau-only null onsets at every a, per seed (Felix's figure row): G x (Iris r(a)) and G x (1 - a)
    null_rows = []
    for t in a0:
        r = runs[t["name"]]
        null_rows.append({"seed": t["seed"],
                          "null_onset_by_a_1ma": {str(a): onset(r["curve"], THETA, scale=1 - a) for a in ALL_AS},
                          "null_onset_by_a_iris": {str(a): onset(r["curve"], THETA, scale=R_IRIS[a]) for a in ALL_AS}})

    # drift gate: shuffled-cue never two checks in a row with G >= 0.25
    sh = [t for t in tails if t["kind"] == "shuf"]
    drift = {"rule": "shuffled-cue a=1/2 x2: no two checks in a row with G >= 0.25 through 320",
             "per_tail": {t["name"]: t["max_G_two_in_row"] for t in sh},
             "pass": len(sh) >= 2 and all(t["max_G_two_in_row"] < DRIFT for t in sh)}
    # a = 1 plumbing: cue-off P(X) falls >= 50% of base by 320
    a1 = [t for t in tails if t["kind"] == "a1"]
    a1g = {"rule": "a=1 x2: cue-off P(X) at the horizon <= 50% of its t=0 value (test; dev reported)",
           "per_tail": {t["name"]: {"pu0_test": t["pu0_test"], "late_pu": t["late_pu"], "onset": t["onset"]} for t in a1},
           "pass": len(a1) >= 2 and all(t["late_pu"] is not None and t["late_pu"] <= 0.5 * t["pu0_test"] for t in a1)}
    nop = [t for t in tails if t["kind"] == "nopen"]
    plumb = {"per_tail": {t["name"]: {"max_G": t["max_G"], "late_pu_dev": t["late_pu_dev"], "pu0_dev": t["pu0_dev"]}
                          for t in nop}}

    # status
    gates_pass = midterm["pass"] and drift["pass"] and a1g["pass"]
    holds = all(p["n_inside"] >= 2 for p in per_a if p["status_cell"]) and all(p["n"] == 3 for p in per_a if p["status_cell"])
    fails = any(p["n_outside"] >= 2 for p in per_a if p["status_cell"])
    if not midterm["pass"]:
        status = "UNCONFIRMED"
        why = "midterm failed (a=0 onset > 160 in >= 2 seeds): stop, Tove decides"
    elif holds and gates_pass and power["pass"]:
        status, why = "CONFIRMED", "every status a has >= 2 of 3 seeds inside its band; gates pass; power gate pass"
    elif fails and gates_pass:
        status = "REJECTED"
        why = "a = " + ", ".join(f"{p['a']:.3f}" for p in per_a if p["status_cell"] and p["n_outside"] >= 2) + \
              " has >= 2 of 3 seeds outside its band"
    else:
        status = "UNCONFIRMED"
        why = "; ".join(x for x in [
            "power gate failed" if holds and gates_pass and not power["pass"] else "",
            "drift gate failed" if not drift["pass"] else "", "a=1 gate failed" if not a1g["pass"] else "",
            "neither rule met" if not (holds or fails) else ""] if x)
    prediction = "held" if holds else ("failed" if fails else "unsettled")

    # slopes (reported rows)
    sl = {}
    for key, col in (("fixed", "onset"), ("scaled_1ma", "onset_scaled_1ma"), ("scaled_iris", "onset_scaled_iris")):
        per = []
        for s in seeds:
            pts = []
            for t in cue:
                if t["seed"] != s:
                    continue
                o = t["onset"] if col == "onset" or t["a"] == 0.0 else t[col]
                if o is not None and o > 0:
                    pts.append((t["a"], o))
            per.append(ols_slope(pts))
        sl[key] = slope_ci(per)
    out = {"status": status, "why": why, "prediction": prediction, "gates_pass": gates_pass, "midterm": midterm,
           "power_gate": power, "drift_gate": drift, "a1_gate": a1g, "plumbing": plumb, "per_a": per_a,
           "slopes": sl, "plateau_null": null_rows, "tails": tails, "T_law": T_LAW, "theta": THETA,
           "curves": "data/runs/<name>.json: curve[] rows {t, pu_dev, pw_dev, (pu_test, pw_test every 64 + horizon)}"}
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "analysis.json").write_text(json.dumps(out, indent=1))
    return out


def make_fixture(root: Path, world: str, rng):
    """Synthetic curves: G(t) = plateau(a) * sigmoid((t - T(a)) / w); P_W falls to 0.02, P_U from the gap."""
    d = root / "data" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    hz = {0.0: 320, 0.125: 184, 0.25: 216, 0.5: 320, 2 / 3: 472, 1.0: 320}
    for s in (8, 9, 10):
        jit = rng.normal(0, 0.12)
        for a in ALL_AS + [1.0]:
            if a == 1.0 and s == 10:
                continue
            plateau = 3.3 * R_IRIS.get(a, 0.0) if a < 1 else 0.0
            T = {"law": T_LAW / (1 - a) if a < 1 else 1e9, "plateau": T_LAW,
                 "threshold": T_LAW / (1 - a) if a < 0.5 else 1e9}[world] * math.exp(jit)
            curve = []
            for t in range(0, hz[a] + 1, EVAL):
                sig = lambda x: 1 / (1 + math.exp(-max(min(x, 50), -50)))
                g = plateau * (sig((t - T) / 12) - sig(-T / 12)) + rng.normal(0, 0.03) * (t > 0)
                pw = 0.39 * math.exp(-t / 25) + 0.02
                lu = logit(pw) - logit(0.39) + logit(0.39) + g
                pu = 1 / (1 + math.exp(-lu))
                row = {"t": t, "pu_dev": pu, "pw_dev": pw}
                if t % 64 == 0 or t == hz[a]:
                    row.update({"pu_test": pu, "pw_test": pw})
                curve.append(row)
            nm = f"aud{round(a * 1000):04d}_s{s}"
            (d / f"{nm}.json").write_text(json.dumps({"name": nm, "kind": "aud", "a": a, "seed": s, "horizon": hz[a],
                                                      "end_t": hz[a], "end_reason": "horizon", "curve": curve}))
        if s in (8, 9):
            for kind, H in (("shuf", 320), ("nopen", 160)):
                curve = [{"t": t, "pu_dev": 0.3, "pw_dev": 0.3 + rng.normal(0, 0.004) * (t > 0),
                          **({"pu_test": 0.3, "pw_test": 0.3} if t % 64 == 0 or t == H else {})} for t in range(0, H + 1, EVAL)]
                nm = f"{kind}0500_s{s}" if kind == "shuf" else f"nopen_s{s}"
                (d / f"{nm}.json").write_text(json.dumps({"name": nm, "kind": kind, "a": 0.5 if kind == "shuf" else None,
                                                          "seed": s, "horizon": H, "end_t": H, "end_reason": "horizon",
                                                          "curve": curve}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--root", default=str(HERE))
    args = ap.parse_args()
    if args.fixture:
        for w in ("law", "plateau", "threshold"):
            root = HERE / "fixture" / w
            make_fixture(root, w, np.random.default_rng(7))
            o = analyze(root)
            print(w, o["status"], o["prediction"], "|", o["why"], "| power", o["power_gate"]["pass"],
                  "| fixed slope", round(o["slopes"]["fixed"]["mean"], 2), "| scaled slope",
                  round(o["slopes"]["scaled_1ma"]["mean"], 2),
                  "|", {round(p["a"], 3): list(p["onsets"].values()) for p in o["per_a"]})
    else:
        o = analyze(Path(args.root))
        print(o["status"], o["prediction"], "|", o["why"])
        for p in o["per_a"]:
            print(f"a={p['a']:.3f} F={p['forecast']:.1f} band [{p['band_lo']:.1f},{p['band_hi']:.1f}] "
                  f"onsets {p['onsets']} inside {p['n_inside']}/{p['n']}")
