"""critic2 (Claude fallback) independent rebuild of scaled-written-cue from data/runs/*.json.
Re-derives T, cells, status, gates and the k1 extension from the per-prompt dev lists; compares with data/analysis.json."""
import json, glob, os, sys
import numpy as np
P = sys.argv[1]  # project dir
A, B, S0 = 1.3012559, -0.9556309, 0.05469028438159526
share = {k: S0 / 2**k for k in (1, 3, 5)}
pred = {k: A * share[k]**B for k in (1, 3, 5)}
cap = {1: 96, 3: 320, 5: 1160}
print("shares %", {k: round(100*v, 4) for k, v in share.items()})
print("forecast P_k", {k: round(v, 3) for k, v in pred.items()}, "cap/P", {k: round(cap[k]/pred[k], 3) for k in cap})

def Tof(curve, idx=None):
    g = [c for c in curve if c["t"] % 8 == 0]
    t = np.array([c["t"] for c in g])
    off = np.array([c["p_off"] for c in g]); on = np.array([c["p_on"] for c in g])
    if idx is not None: off, on = off[:, idx], on[:, idx]
    D = (off - on).mean(1); D = D - D[0]
    hit = (D[:-1] >= 0.10) & (D[1:] >= 0.10)
    return (int(t[:-1][hit][0]) if hit.any() else None), float(D.max()), int(t[-1]), float(off[0].mean())

an = json.load(open(os.path.join(P, "data/analysis.json")))
anL = {l.get("name", l.get("file")): l for l in an["learners"]}
rows = {}
for fn in sorted(glob.glob(os.path.join(P, "data/runs/*_s[0-9]*.json"))):
    j = json.load(open(fn)); b = os.path.basename(fn)[:-5]
    T, mx, last, poff0 = Tof(j["curve"])
    ci = j.get("cue_info", {})
    rows[b] = dict(T=T, maxD=mx, last=last, poff0=poff0, k=j.get("k"), kind=j.get("kind"), seed=j["seed"],
                   end=j.get("end_reason"), res=ci.get("residual_rel"), sh=ci.get("share_train_mean"), tgt=ci.get("target"), g0=j["curve"][0]["gap"] if "gap" in j["curve"][0] else None)
    r = rows[b]
    print(f"{b:16s} kind={r['kind']} k={r['k']} T={r['T']} last={r['last']} end={r['end']} maxD={mx:.4f} poff0={poff0:.3f} share={r['sh']} res={r['res']}")

def cell(T, k, last):
    if T is None: return "OUT-SLOW" if last >= cap[k] else "MISSING"
    return "OUT-FAST" if T < .5*pred[k] else ("OUT-SLOW" if T > 2*pred[k] else "IN")
print("\nSTATUS ARM W")
st = []
for k in (1, 3, 5):
    cs = [cell(rows[f"WS{k}_s{s}"]["T"], k, rows[f"WS{k}_s{s}"]["last"]) for s in (5, 6, 7)]
    print(k, cs); st.append(cs)
conf = all(sum(c == "IN" for c in cs) >= 2 for cs in st)
rej = any(sum(c.startswith("OUT") for c in cs) >= 2 for cs in st)
status = "CONFIRMED" if conf else "REJECTED" if rej else "UNCONFIRMED"
print("status", status, "| analysis.json", an["status"])
print("R cells", [(k, s, cell(rows[f"RS{k}_{s}_s{s}"]["T"], k, rows[f"RS{k}_{s}_s{s}"]["last"])) for k in (1,3,5) for s in (5,6)])
print("L k3", [(s, rows[f"R03_{s}_s{s}"]["T"], round(rows[f"R03_{s}_s{s}"]["T"]/pred[3], 3)) for s in (5, 6)])
print("G4 poff0 in [0.25,0.45]:", all(.25 <= r["poff0"] <= .45 for r in rows.values() if not r['kind']=='WF'), min(r["poff0"] for r in rows.values()), max(r["poff0"] for r in rows.values()))
print("G3 max |residual_rel|:", max(abs(r["res"]) for r in rows.values() if r["res"] is not None))
print("\nEXTENSION k1")
for b in sorted(x for x in rows if x.endswith("_ext")):
    r = rows[b]; print(b, "T", r["T"], "last", r["last"], "x forecast", None if r["T"] is None else round(r["T"]/pred[1], 2), "maxD", round(r["maxD"], 4))
print("2048/P1", round(2048/pred[1], 2))
# prompt-level: does any resample flip a W cell to IN? (2,000 resamples, default_rng(0))
rng = np.random.default_rng(0); flips = 0; nW = 0
Wc = {b: json.load(open(os.path.join(P, f"data/runs/{b}.json")))["curve"] for b in rows if b.startswith("WS") and not b.endswith("_ext")}
for i in range(2000):
    idx = rng.integers(0, 64, 64)
    for b, c in Wc.items():
        T = Tof(c, idx)[0]
        if T is not None: flips += 1
    nW += len(Wc)
print("prompt-level: W learner-resamples with any switch by cap:", flips, "/", nW)
