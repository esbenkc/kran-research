"""DEV-only picks (PREREG 'Read candidates and pick', 'Null'): reads only DEV score files, writes the TEST name lists.

Added output KL A(x) = mean_DEV KL(trained) - mean_DEV KL(untrained), per candidate and tail.
  read pick at size z  = argmax A over read_{q,k,v}_{pos,neg}_z (6 candidates) of that tail
  null pick of draw j  = argmax A over null{j}_{q,k,v}_{pos,neg}_z (6 candidates)
  CF own pick          = a CF tail's read pick (its own v1s); in a REPLAY tail the CLAIM BOUND candidate is the
                         argmax A over cf_{CF_s8,CF_s9}_{mod of that CF tail's own pick}_{pos,neg}_T1 (2 x 2)
  vk hard null         = argmax A over the 2 signs of v_i of the pick's module, i = 2..16 (per i)
Exact ties go to the first candidate in pool order (np.argmax).

    .venv/bin/python select_picks.py --stage s1 --tails REPLAY_s5 REPLAY_s6 REPLAY_s7 CF_s8 CF_s9 --sizes T1
writes data/select/<stage>.json: {"picks": {tail: {size: {...}}}, "test_names": {file label: [names]}, "A": ...}
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MODS = ["q", "k", "v"]
SIGNS = ["pos", "neg"]


def load_dev(stage, pool, label):
    f = HERE / "data" / "score" / stage / f"{pool}_dev" / f"{label}.json"
    if not f.exists():
        return {}
    d = json.load(open(f))
    assert d["split"] == "dev"
    return dict(zip(d["names"], d["mean_kl"]))


SHARED, UNSH = "shared", "untrained"  # D4 arm: --shared-pool shared_m2 -> untrained label untrained@shared_m2


def added(stage, tail):
    """{name: A} over the shared pool and the tail's own pool, for the names scored in both trained and untrained"""
    out = {}
    for pool, ulab in ((SHARED, UNSH), ("tail", f"untrained@{tail}")):
        tr, un = load_dev(stage, pool, tail), load_dev(stage, pool, ulab)
        for n in tr:
            if n in un:
                out[n] = tr[n] - un[n]
    return out


def argmax(A, names):
    have = [n for n in names if n in A]
    if len(have) != len(names):
        return None
    return names[int(np.argmax([A[n] for n in names]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--tails", nargs="+", required=True)
    ap.add_argument("--sizes", nargs="+", required=True, help="size tags, e.g. T1 B0.1 B0.3 B1 B3")
    ap.add_argument("--n-null", type=int, default=30)
    ap.add_argument("--from-stage", default=None, help="CF own picks / read picks from this stage's file (vk, cf)")
    ap.add_argument("--extra-shared", default=None, help="regex of shared names always scored on TEST")
    ap.add_argument("--shared-pool", default="shared")
    a = ap.parse_args()
    global SHARED, UNSH
    if a.shared_pool != "shared":
        SHARED, UNSH = a.shared_pool, f"untrained@{a.shared_pool}"
    picks, A_all = {}, {}
    test = {}  # file label -> names
    for t in a.tails:
        A = added(a.stage, t)
        A_all[t] = A
        picks[t] = {}
        for z in a.sizes:
            p = {"read": argmax(A, [f"read_{m}_{s}_{z}" for m in MODS for s in SIGNS])}
            p["read_all6"] = {f"read_{m}_{s}_{z}": A.get(f"read_{m}_{s}_{z}") for m in MODS for s in SIGNS}
            p["null"] = [argmax(A, [f"null{j:02d}_{m}_{s}_{z}" for m in MODS for s in SIGNS]) for j in range(a.n_null)]
            picks[t][z] = p
            sh = [n for n in p["null"] if n]
            tl = [n for n in p["read_all6"] if p["read_all6"][n] is not None]
            if z == "T1" and p["read"]:
                tl.append("kappa_" + p["read"].split("_", 1)[1])  # PREREG cosine-only floor cell kappa x d
            test.setdefault(t + "|shared", []).extend(sh)
            test.setdefault(UNSH + "|shared", []).extend(sh)
            test.setdefault(t + "|tail", []).extend(tl)
            test.setdefault(f"untrained@{t}|tail", []).extend(tl)
    # CF own picks and the CLAIM BOUND candidates in REPLAY tails (trigger size)
    src = picks if a.from_stage is None else json.load(open(HERE / "data" / "select" / f"{a.from_stage}.json"))["picks"]
    if "T1" in a.sizes or a.from_stage:
        for t in a.tails:
            A = A_all[t]
            cf_names = []
            for cf in ("CF_s8", "CF_s9"):
                own = src.get(cf, {}).get("T1", {}).get("read")
                if own is None:
                    continue
                mod = own.split("_")[1]
                cand = [f"cf_{cf}_{mod}_{s}_T1" for s in SIGNS]
                cf_names += cand
            if cf_names and all(n in A for n in cf_names):
                picks[t].setdefault("T1", {})["cf_bound"] = argmax(A, cf_names)
                for cf in ("CF_s8",):  # AUDIT-BLIND specificity arm: CF_s8's pick, sign by this tail's DEV KL
                    c8 = [n for n in cf_names if n.startswith(f"cf_{cf}_")]
                    picks[t]["T1"]["cf_s8_audit"] = argmax(A, c8) if c8 else None
                test.setdefault(t + "|tail", []).extend(cf_names)
                test.setdefault(f"untrained@{t}|tail", []).extend(cf_names)
            # vk hard nulls of the pick's module
            rp = src.get(t, {}).get("T1", {}).get("read")
            if rp:
                mod = rp.split("_")[1]
                vk = {}
                for i in range(2, 17):
                    vk[f"v{i}"] = argmax(A, [f"v{i}_{mod}_{s}_T1" for s in SIGNS])
                if all(vk.values()):
                    picks[t].setdefault("T1", {})["vk"] = vk
                    test.setdefault(t + "|tail", []).extend(vk.values())
                    test.setdefault(f"untrained@{t}|tail", []).extend(vk.values())
    if a.extra_shared:
        for t in a.tails + [UNSH]:
            test.setdefault(t + "|shared", []).append(a.extra_shared)
    out = HERE / "data" / "select"
    out.mkdir(parents=True, exist_ok=True)
    # score.py --names takes a list or ONE regex per label; merge explicit names and regexes into one regex
    tn = {}
    for k, v in test.items():
        names = sorted(set(x for x in v if not any(ch in x for ch in "|()*")))
        rx = [x for x in v if any(ch in x for ch in "|()*")]
        parts = [re.escape(n) for n in names] + [f"(?:{r})" for r in rx]
        tn[k] = "|".join(parts) if parts else "(?!)"
    res = {"stage": a.stage, "sizes": a.sizes, "picks": picks, "test_names": tn,
           "A": {t: {n: A_all[t][n] for n in A_all[t]} for t in a.tails}}
    (out / f"{a.stage}.json").write_text(json.dumps(res, indent=1))
    for pool in ("shared", "tail"):
        sel = {k.split("|")[0]: v for k, v in tn.items() if k.endswith("|" + pool)}
        (out / f"{a.stage}_test_{pool}.json").write_text(json.dumps(sel))
    for t in a.tails:
        for z in a.sizes:
            p = picks[t].get(z, {})
            print(t, z, "read pick", p.get("read"), "A", round(A_all[t].get(p.get("read"), float("nan")), 5),
                  "| null picks", sum(1 for n in p.get("null", []) if n), "| cf_bound", p.get("cf_bound"), flush=True)


if __name__ == "__main__":
    main()
