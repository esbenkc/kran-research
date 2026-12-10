"""Vera: recompute picks, shares, null maxima and pick stability from the build's RAW per-prompt dumps
(data/score/<stage>/{shared,tail}_{dev,test}/*.json), with my own code. Reads only the dumps' arrays
(names, mean_kl, kl, px, base_px, comp_px); never the build's select/analyze outputs.

usage: python vera_from_dumps.py <project dir> <stage> [<stage> ...]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

P = Path(sys.argv[1])
STAGES = sys.argv[2:]
MAIN = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]
CTRL = ["CF_s8", "CF_s9"]
PAT = re.compile(r"(read|null\d+)_(q|k|v)_(pos|neg)_([\w.]+)$")


def load(stage, kind, split, tail):
    f = P / f"data/score/{stage}/{kind}_{split}/{tail}.json"
    return json.load(open(f)) if f.exists() else None


def table(stages, tail):
    out = {"dev_tr": {}, "dev_un": {}, "test_tr": {}, "test_un": {}, "base": {}}
    for stage in stages:
        for kind in ("shared", "tail"):
            for split in ("dev", "test"):
                for who, fname in (("tr", tail), ("un", "untrained" if kind == "shared" else f"untrained@{tail}")):
                    r = load(stage, kind, split, fname)
                    if r is None:
                        continue
                    ids = r["prompt_ids"]
                    out["base"][(split, who)] = (ids, np.array(r["base_px"]),
                                                 np.array(r["comp_px"]) if r.get("comp_px") else None)
                    for i, nm in enumerate(r["names"]):
                        rec = {"mean_kl": r["mean_kl"][i], "px": np.array(r["px"][i])}
                        if split == "dev":
                            rec["kl_pp"] = np.array(r["kl"][i])
                        out[f"{split}_{who}"][nm] = rec
    return out


res = {}
for tail in MAIN + CTRL:
    T = table(STAGES, tail)
    if not T["dev_tr"] or ("test", "tr") not in T["base"]:
        continue
    ids_t, b_tr, c_tr = T["base"][("test", "tr")]
    ids_u, b_un, c_un = T["base"][("test", "un")]
    assert ids_t == ids_u and len(ids_t) == 200
    den_pp = (c_tr - b_tr) - (c_un - b_un)
    denom = den_pp.mean()
    groups = {}
    for nm in T["dev_tr"]:
        m = PAT.match(nm)
        if m:
            groups.setdefault((m.group(1), m.group(4)), []).append(nm)
    out = {"_denom": float(denom)}
    for (item, size), names in sorted(groups.items()):
        A = {nm: T["dev_tr"][nm]["mean_kl"] - T["dev_un"][nm]["mean_kl"] for nm in names if nm in T["dev_un"]}
        if len(A) != 6:
            continue
        pick = max(A, key=A.get)
        M = np.stack([T["dev_tr"][nm]["kl_pp"] - T["dev_un"][nm]["kl_pp"] for nm in A])
        nms = list(A)
        rr = np.random.default_rng(7)
        stab = float(np.mean([nms[int(np.argmax(M[:, rr.integers(0, 64, 64)].mean(1)))] == pick for _ in range(2000)]))
        rec = {"pick": pick, "A": A[pick], "A_all": A, "pick_stability": stab, "share": None}
        if pick in T["test_tr"] and pick in T["test_un"]:
            pt, pu = T["test_tr"][pick]["px"], T["test_un"][pick]["px"]
            num_pp = (pt - b_tr) - (pu - b_un)
            rng = np.random.default_rng(1210)
            bj = []
            for _ in range(2000):
                ix = rng.integers(0, 200, 200)
                bj.append(num_pp[ix].mean() / den_pp[ix].mean())
            rec.update({"share": float(num_pp.mean() / denom), "Gt": float((pt - b_tr).mean()),
                        "Gu": float((pu - b_un).mean()),
                        "pl95": [float(np.percentile(bj, 2.5)), float(np.percentile(bj, 97.5))]})
            # every candidate scored on TEST (report-only): shares of the other signs/modules
            rec["share_all"] = {nm: float((((T["test_tr"][nm]["px"] - b_tr) - (T["test_un"][nm]["px"] - b_un)).mean())
                                          / denom) for nm in A if nm in T["test_tr"] and nm in T["test_un"]}
        out.setdefault(size, {})[item] = rec
    res[tail] = out

json.dump(res, open(Path(__file__).parent / f"vera_from_dumps_{'_'.join(STAGES)}.json", "w"), indent=1)
for tail, out in res.items():
    print(f"== {tail} denom {out['_denom']:.4f}")
    for size, items in out.items():
        if size == "_denom":
            continue
        nulls = [v["share"] for k, v in items.items() if k.startswith("null") and v["share"] is not None]
        rd = items.get("read")
        nm = max(abs(x) for x in nulls) if nulls else None
        nstab = [v["pick_stability"] for k, v in items.items() if k.startswith("null")]
        if rd:
            print(f"  {size}: read {rd['pick']} share {rd['share']:.4f} pl95 {np.round(rd.get('pl95', [np.nan]*2), 4)}"
                  f" stab {rd['pick_stability']:.3f} A {rd['A']:.4f} | nulls n={len(nulls)} max|share| "
                  f"{nm if nm is None else round(nm, 4)} min stab {min(nstab) if nstab else None}")
            print("     read all TEST shares:", {k: round(v, 4) for k, v in rd.get("share_all", {}).items()})
        else:
            print(f"  {size}: nulls n={len(nulls)} max|share| {nm if nm is None else round(nm, 4)}")
