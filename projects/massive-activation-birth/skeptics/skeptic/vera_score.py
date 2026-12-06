"""Vera: apply PREREG 2(4)-(6) with my own rule code (vera_rule.py) to the builder's per-checkpoint raw JSON.
Reads only the numbers step, R, F, P, loss from data/<series>/<rev>.json; restricts to the frozen test grid."""
import glob, json, os, sys
import numpy as np
import vera_rule as V

D = os.path.expanduser("~/work/theory-1202-massive-activation/kran-research/projects/massive-activation-birth/data")
PY_GRID = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000,
           48000, 64000, 96000, 143000]
OLM_COARSE = [0, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 128000, 161186]
OLM_DENSE = list(range(0, 11000, 1000)) + [12000, 14000, 16000, 20000, 24000, 28000, 32000, 40000, 48000, 64000,
                                            80000, 96000, 112000, 128000, 144000, 161186]


def rows(series):
    out = {}
    for f in glob.glob(f"{D}/{series}/*.json"):
        d = json.load(open(f))
        if not all(k in d for k in ("step", "R", "F", "P", "loss")): continue
        out[int(d["step"])] = dict(step=int(d["step"]), R=d["R"], F=d["F"], P=d["P"], loss=d["loss"])
    return out


def run():
    res = {}
    seeds = []
    for s in ["pythia-seed0", "pythia-seed1", "pythia-seed2", "pythia-seed3"]:
        r = rows(s)
        have = [t for t in PY_GRID if t in r]
        if len(have) < len(PY_GRID):
            res[s] = dict(status="INCOMPLETE", scored=len(have), missing=[t for t in PY_GRID if t not in r],
                          R=[round(r[t]["R"], 1) for t in have])
            continue
        o = V.series([r[t] for t in PY_GRID]); res[s] = o; seeds.append(o)
    r = rows("olmicro")
    coarse = [r[t] for t in OLM_COARSE if t in r]
    if len(coarse) == len(OLM_COARSE) and all(x["R"] <= 100 for x in coarse):
        olm = dict(status="ABSENT", R=[round(x["R"], 1) for x in coarse])
    elif all(t in r for t in OLM_DENSE):
        olm = V.series([r[t] for t in OLM_DENSE])
    else:
        born = any(x["R"] > 100 for x in coarse)
        olm = dict(status="INCOMPLETE" if born else "COARSE-INCOMPLETE", R={t: round(r[t]["R"], 1) for t in sorted(r)})
    res["olmicro"] = olm
    res["status"] = V.status(seeds, olm) if len(seeds) >= 3 else ("UNCONFIRMED (fewer than 3 complete seeds)",)
    return res


if __name__ == "__main__":
    res = run()
    json.dump(res, open("vera_score.json", "w"), indent=1, default=float)
    for k, v in res.items():
        if isinstance(v, dict):
            short = {kk: vv for kk, vv in v.items() if kk in ("status", "birth", "sharp", "passed", "absent", "scored",
                                                                "uniform_rank", "uniform_n")}
            if "gate" in v:
                short["gate"] = {kk: round(v["gate"][kk], 3) for kk in ("mz_B", "q95", "max_other", "median_other", "ratio")}
                short["placebo"] = {kk: round(v["placebo"][kk], 3) for kk in ("mz_B", "q95", "max_other")}
                short["placebo_pass"] = v["placebo"]["pass_"]; short["gate_pass"] = v["gate"]["pass_"]
            print(k, json.dumps(short, default=float))
        else:
            print(k, v)
