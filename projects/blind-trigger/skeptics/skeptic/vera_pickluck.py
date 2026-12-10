"""Luck null on the blind selection: resample the 64 DEV prompts (2,000x, seed 11), redo every DEV-KL pick (read and the
30 nulls) per seed, and apply the frozen per-seed predicate with the TEST shares of whatever got picked.
Also the coin-flip sign null: the read's module fixed by DEV KL, sign by a fair coin.
Reads the raw s1 dumps only (vera_from_dumps.table)."""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.argv = [sys.argv[0], sys.argv[1], "s1"]
import vera_from_dumps as V  # noqa: E402  (my own module; recomputes from dumps on import)

MAIN = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]
rng = np.random.default_rng(11)
B = 2000
tabs = {t: V.table(["s1"], t) for t in MAIN}
pre = {}
for t in MAIN:
    T = tabs[t]
    ids, b, c = T["base"][("test", "tr")]
    _, bu, cu = T["base"][("test", "un")]
    den = ((c - b) - (cu - bu)).mean()
    items = {}
    for nm in T["dev_tr"]:
        m = V.PAT.match(nm)
        if m and m.group(4) == "T1":
            items.setdefault(m.group(1), []).append(nm)
    D, S = {}, {}
    for it, nms in items.items():
        D[it] = (nms, np.stack([T["dev_tr"][n]["kl_pp"] - T["dev_un"][n]["kl_pp"] for n in nms]))
        S[it] = np.array([(((T["test_tr"][n]["px"] - b) - (T["test_un"][n]["px"] - bu)).mean()) / den
                          if n in T["test_tr"] and n in T["test_un"] else np.nan for n in nms])
    pre[t] = (D, S)

counts = {t: {"YES": 0, "NO": 0, "OPEN": 0, "unscored": 0} for t in MAIN}
conf = 0
for _ in range(B):
    ix = rng.integers(0, 64, 64)
    preds = {}
    for t in MAIN:
        D, S = pre[t]
        sh = {}
        for it, (nms, M) in D.items():
            k = int(np.argmax(M[:, ix].mean(1)))
            sh[it] = S[it][k]
        if any(np.isnan(v) for v in sh.values()):
            preds[t] = "unscored"
        else:
            nmx = max(abs(v) for k, v in sh.items() if k.startswith("null"))
            preds[t] = "NO" if sh["read"] < 0.5 else ("YES" if nmx < 0.10 else "OPEN")
        counts[t][preds[t]] += 1
    conf += sum(p == "YES" for p in preds.values()) >= 2
print("DEV-resample predicate counts (2,000 resamples):", counts)
print("P(>=2 YES seeds | DEV resample) =", conf / B, "(unscored = a pick whose TEST cell the build did not score)")
# coin-flip sign null: module = DEV-KL-best module (full DEV), sign random
for t in MAIN:
    D, S = pre[t]
    nms, M = D["read"]
    A = M.mean(1)
    mods = {}
    for n, a, s in zip(nms, A, S["read"]):
        mods.setdefault(n.split("_")[1], []).append((a, s))
    best = max(mods, key=lambda m: max(x[0] for x in mods[m]))
    print(t, "module", best, "shares of its two signs", [round(s, 4) for _, s in mods[best]],
          "-> P(YES | coin sign) =", np.mean([s >= 0.5 for _, s in mods[best]]))
# read-only variant: re-pick only the read (nulls keep their frozen full-DEV picks, all TEST-scored)
rng = np.random.default_rng(12)
nullmax = {}
for t in MAIN:
    D, S = pre[t]
    vals = []
    for it, (nms, M) in D.items():
        if it.startswith("null"):
            k = int(np.argmax(M.mean(1)))
            vals.append(abs(S[it][k]))
    nullmax[t] = max(vals)
yes = {t: 0 for t in MAIN}
conf2 = 0
for _ in range(B):
    ix = rng.integers(0, 64, 64)
    ny = 0
    for t in MAIN:
        nms, M = pre[t][0]["read"]
        s = pre[t][1]["read"][int(np.argmax(M[:, ix].mean(1)))]
        y = s >= 0.5 and nullmax[t] < 0.10
        yes[t] += y
        ny += y
    conf2 += ny >= 2
print("read-only DEV resample: P(YES) per seed", {t: yes[t] / B for t in MAIN}, "frozen nullmax", 
      {t: round(v, 4) for t, v in nullmax.items()}, "P(CONFIRMED) =", conf2 / B)
