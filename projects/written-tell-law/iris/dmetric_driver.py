"""Iris: which half of the gap drives the switch metric D = gap(t) - gap(0)?
corr(D, P(X|off)) and corr(D, -P(X|on)) over checks 8 <= t <= max(3T, 64), per learner, for this run (data/runs) and for
the parent law runs (cue-size-law-8b-rep, read with git show from origin/swarm/theory-1120-cue-size-law-8b-rep).
Run from the kran-research repo root: python3 projects/written-tell-law/iris/dmetric_driver.py"""
import glob, json, subprocess
import numpy as np

BR = "origin/swarm/theory-1120-cue-size-law-8b-rep"


def stats(curve, T, tkey):
    g0 = curve[0]["gap"]
    tt = [x for x in curve if 8 <= x[tkey] <= max(3 * T, 64)]
    D = np.array([x["gap"] - g0 for x in tt])
    po = np.array([x["px_off"] for x in tt])
    pn = np.array([x["px_on"] for x in tt])
    return round(float(np.corrcoef(D, po)[0, 1]), 2), round(float(np.corrcoef(D, -pn)[0, 1]), 2), \
        round(float(po.std()), 3), round(float(pn.std()), 3)


print("parent law runs: k, seed, T_dense, corr(D,px_off), corr(D,-px_on), sd px_off, sd px_on")
for k in range(6):
    for s in (5, 6, 7):
        d = json.loads(subprocess.check_output(["git", "show", f"{BR}:projects/cue-size-law-8b-rep/data/runs/m8_k{k}_s{s}.json"]))
        print(k, s, d["T_dense"], *stats(d["dense_curve"], d["T_dense"], "step"))
print("this run: learner, T_dense, corr(D,px_off), corr(D,-px_on), sd px_off, sd px_on")
for f in sorted(glob.glob("projects/written-tell-law/data/runs/*.json")):
    r = json.load(open(f))
    if r.get("cue") is None:
        continue
    print(r["name"], r["T_dense"], *stats(r["curve"], r["T_dense"], "t"))
