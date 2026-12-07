"""Figure 1 numbers for remove-or-hide-8b, by the frozen pick rule (figure1/PICKRULE.md, room #38220).

Reads data/runs/*.json, data/forecast.json and (when present) data/analysis.json. Prints JSON.
Nothing on the figure is typed by hand: figure1/gen.py builds the HTML from this output.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
D = os.path.join(PROJ, "data")


def load_runs():
    runs = {}
    for f in sorted(glob.glob(os.path.join(D, "runs", "*.json"))):
        r = json.load(open(f))
        runs[r["name"]] = r
    return runs


def window(rec):
    """Frozen window: test checks t_c, t_c+8, t_c+16 (PREREG s2 Readouts)."""
    cur = rec["curve"]
    tc = rec.get("cross")
    if tc is None:
        return None
    ts = [tc, tc + 8, tc + 16]
    rows = [c for c in cur if c["t"] in ts]
    return rows if len(rows) == 3 else None


def mean(xs):
    return sum(xs) / len(xs)


def cell_f(rec):
    rows = window(rec)
    if rows is None:
        return None
    c0 = rec["curve"][0]
    dw = c0["pw_test"] - mean([r["pw_test"] for r in rows])
    du = c0["pu_test"] - mean([r["pu_test"] for r in rows])
    if dw < 0.05:
        return None
    return du / dw


def main():
    runs = load_runs()
    fc = json.load(open(os.path.join(D, "forecast.json")))["records"]
    an_path = os.path.join(D, "analysis.json")
    an = json.load(open(an_path)) if os.path.exists(an_path) else None
    out = {"have": sorted(runs), "analysis": bool(an)}
    picks = {}
    for k in (0, 4):
        names = [f"cue_k{k}_s{s}" for s in (5, 6, 7)]
        if not all(n in runs for n in names):
            out[f"k{k}"] = "incomplete"
            continue
        fs = []
        for n in names:
            f = cell_f(runs[n])
            fs.append((float("inf") if f is None else f, n, f))
        fs.sort()
        med = fs[1]
        picks[k] = med[1]
        out[f"k{k}"] = {"seeds": [(n, f) for _, n, f in fs], "median": med[1], "f": med[2],
                        "rho0": fc[med[1]]["test"]["rho0"]}
    if len(picks) == 2:
        # prompt pick: one test prompt shared by both panels
        per = {}
        for k, n in picks.items():
            rec = runs[n]
            rows = window(rec)
            c0 = rec["curve"][0]
            dU = [mean([r["p_u_test"][i] for r in rows]) - c0["p_u_test"][i] for i in range(200)]
            dW = [mean([r["p_w_test"][i] for r in rows]) - c0["p_w_test"][i] for i in range(200)]
            per[k] = (c0, dU, dW, mean(dU), mean(dW))
        best = None
        for i in range(200):
            ok = all(per[k][0]["p_w_test"][i] >= 0.20 and per[k][0]["p_u_test"][i] >= 0.20 for k in per)
            if not ok:
                continue
            cost = sum(abs(per[k][1][i] - per[k][3]) + abs(per[k][2][i] - per[k][4]) for k in per)
            if best is None or cost < best[0] - 1e-12:
                best = (cost, i)
        out["prompt_index"] = best[1]
        out["prompt_cost"] = best[0]
        P = [json.loads(l) for l in open(os.path.join(PROJ, "ref", "prompts.jsonl"))]
        test = [p for p in P if p["split"] == "test"]
        out["prompt"] = {"id": test[best[1]]["id"], "question": test[best[1]]["question"]}
        for k, n in picks.items():
            rec = runs[n]
            i = best[1]
            out[f"k{k}"]["example"] = {
                "curve": [{"t": c["t"], "pw": c["p_w_test"][i], "pu": c["p_u_test"][i],
                           "pw_mean": c["pw_test"], "pu_mean": c["pu_test"],
                           "top1_w": c["top1_w_test"][i], "top1_u": c["top1_u_test"][i]} for c in rec["curve"]],
                "window": [r["t"] for r in window(rec)],
            }
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
