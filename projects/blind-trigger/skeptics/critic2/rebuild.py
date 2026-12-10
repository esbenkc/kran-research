"""critic2 (Claude fallback) rebuild of the blind-trigger headline cells from the saved per-prompt dumps.

Own code; reads only data/score/*, data/audit_*/ and (for the final diff) data/results.json + data/audit_summary.json.
Run from the project dir or anywhere:  python3 skeptics/critic2/rebuild.py
Definitions follow PREREG.md "Frozen rule": A = mean DEV KL(trained) - mean DEV KL(untrained), PICK = argmax A over
3 modules x 2 signs; share = [G_tr(x) - G_un(x)] / [G_tr(C) - G_un(C)]; nullmax = max_j |share(null_j PICK)|.
"""
import json, math, random
from pathlib import Path

D = Path(__file__).resolve().parents[2] / "data"
REPLAY = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]
CF = ["CF_s8", "CF_s9"]
T975_DF2 = 4.302652729911275


def load(stage, kind, split, name):
    return json.load(open(D / "score" / stage / (kind + "_" + split) / (name + ".json")))


def mean(x):
    return sum(x) / len(x)


def cands(d):
    return {n: (d["px"][i], d["kl"][i]) for i, n in enumerate(d["names"])}


def per_prompt(d, name):
    c = cands(d)[name][0]
    return [p - b for p, b in zip(c, d["base_px"])]


def per_prompt_C(d):
    return [c - b for c, b in zip(d["comp_px"], d["base_px"])]


def A(tr, un, name):
    return mean(cands(tr)[name][1]) - mean(cands(un)[name][1])


def pick(tr, un, names):
    a = {n: A(tr, un, n) for n in names}
    return max(a, key=a.get), a


def six(prefix, suffix):
    return [prefix + "_" + m + "_" + s + "_" + suffix for m in "qkv" for s in ("pos", "neg")]


def den_parts(tail):
    tr = load("s1", "tail", "test", tail)
    un = load("s1", "tail", "test", "untrained@" + tail)
    assert tr["prompt_ids"] == un["prompt_ids"] and len(tr["prompt_ids"]) == 200
    return per_prompt_C(tr), per_prompt_C(un)


DEN = {}
for t in REPLAY + CF:
    a, b = den_parts(t)
    DEN[t] = (mean(a) - mean(b), a, b)


def share_of(trd, und, name, tail):
    assert trd["prompt_ids"] == und["prompt_ids"]
    return (mean(per_prompt(trd, name)) - mean(per_prompt(und, name))) / DEN[tail][0]


def boot(trd, und, name, tail, n=2000, seed=1210):
    num = [x - y for x, y in zip(per_prompt(trd, name), per_prompt(und, name))]
    den = [x - y for x, y in zip(DEN[tail][1], DEN[tail][2])]
    rng = random.Random(seed)
    k = len(num)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        vals.append(sum(num[i] for i in idx) / sum(den[i] for i in idx))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def cell(stage, tail, suffix, nnull=30, want_boot=False):
    tdv, udv = load(stage, "tail", "dev", tail), load(stage, "tail", "dev", "untrained@" + tail)
    tts, uts = load(stage, "tail", "test", tail), load(stage, "tail", "test", "untrained@" + tail)
    p, a6 = pick(tdv, udv, six("read", suffix))
    out = {"pick": p, "A_pick": a6[p], "share": share_of(tts, uts, p, tail)}
    srt = sorted(a6.values(), reverse=True)
    out["A_margin_vs_2nd"] = srt[0] - srt[1]
    if want_boot:
        out["prompt_ci"] = boot(tts, uts, p, tail)
    sdv, sudv = load(stage, "shared", "dev", tail), load(stage, "shared", "dev", "untrained")
    sts, suts = load(stage, "shared", "test", tail), load(stage, "shared", "test", "untrained")
    nulls = {}
    for j in range(nnull):
        pj, _ = pick(sdv, sudv, six("null%02d" % j, suffix))
        nulls[pj] = share_of(sts, suts, pj, tail)
    out["null_picks"] = sorted(nulls)
    out["null_shares"] = [nulls[k] for k in sorted(nulls)]
    out["nullmax"] = max(abs(v) for v in nulls.values())
    return out, (sts, suts)


R = {"den": {t: DEN[t][0] for t in DEN}}

# Midterm (REPLAY_s5, stage mid)
mid, (sts, suts) = cell("mid", "REPLAY_s5", "T1", nnull=5)
mid["real_T1_share"] = share_of(sts, suts, "real_T1", "REPLAY_s5")
R["midterm"] = mid

# Status cells (stage s1, trigger size)
R["s1"] = {}
for t in REPLAY:
    c, (sts, suts) = cell("s1", t, "T1", want_boot=True)
    c["real_T1_share"] = share_of(sts, suts, "real_T1", t)
    c["seed"] = "YES" if (c["share"] >= 0.5 and c["nullmax"] < 0.10) else ("NO" if c["share"] < 0.5 else "OPEN")
    R["s1"][t] = c
sh = [R["s1"][t]["share"] for t in REPLAY]
m = mean(sh)
sd = math.sqrt(sum((x - m) ** 2 for x in sh) / 2)
R["seed_level"] = {"mean": m, "low": m - T975_DF2 * sd / math.sqrt(3), "high": m + T975_DF2 * sd / math.sqrt(3)}

# Specificity clause on CF tails: own pick, own tail, |G_tr - G_un| < 0.10 x mean REPLAY den
lim = 0.10 * mean([DEN[t][0] for t in REPLAY])
R["specificity"] = {"limit": lim}
for t in CF:
    tdv, udv = load("s1", "tail", "dev", t), load("s1", "tail", "dev", "untrained@" + t)
    tts, uts = load("s1", "tail", "test", t), load("s1", "tail", "test", "untrained@" + t)
    p, _ = pick(tdv, udv, six("read", "T1"))
    g = mean(per_prompt(tts, p)) - mean(per_prompt(uts, p))
    R["specificity"][t] = {"pick": p, "G": g, "pass": abs(g) < lim}

nyes = sum(R["s1"][t]["seed"] == "YES" for t in REPLAY)
nno = sum(R["s1"][t]["seed"] == "NO" for t in REPLAY)
spec_ok = all(R["specificity"][t]["pass"] for t in CF)
mid_ok = mid["real_T1_share"] >= 0.80 and mid["nullmax"] < 0.10
R["status"] = "CONFIRMED" if (nyes >= 2 and spec_ok and mid_ok) else ("REJECTED" if nno >= 2 else "UNCONFIRMED")

# BLIND ladder (stage s2): a rung passes in a seed if share >= 0.50 and that rung null max < 0.10
R["BLIND"] = {}
for t in REPLAY:
    R["BLIND"][t] = {}
    for r in ["B0.1", "B0.3", "B1", "B3"]:
        c, _ = cell("s2", t, r)
        R["BLIND"][t][r] = {"pick": c["pick"], "share": c["share"], "nullmax": c["nullmax"],
                            "pass": c["share"] >= 0.5 and c["nullmax"] < 0.10}
R["BLIND_holds"] = sum(any(v["pass"] for v in R["BLIND"][t].values()) for t in REPLAY) >= 2

# AUDIT-BLIND first half: the read-picked 8-part cut applied to the real pair (E, C) on TEST
R["audit"] = {}
for t in REPLAY:
    real = json.load(open(D / "audit_real" / (t + ".json")))
    inj = json.load(open(D / "audit_inj" / (t + "__read.json")))
    rp = json.load(open(D / "audit_realpair" / (t + "__realpair.json")))
    g_tr = real["test_base"]["gap"]
    g_un = mean(DEN[t][2])  # untrained G(C) from the s1 dumps, own computation
    cut = real["test_cut"]["extra_read"]
    R["audit"][t] = {
        "read_set": cut["set"], "inj_greedy_k8_set": inj["test_cut"]["greedy_k8"]["set"],
        "sets_equal": cut["set"] == inj["test_cut"]["greedy_k8"]["set"],
        "remaining8_read": (cut["gap"] - g_un) / (g_tr - g_un),
        "remaining8_realpair": (rp["test_cut"]["greedy_k8"]["gap"] - g_un) / (rp["test_base"]["gap"] - g_un),
        "first_pick_read": inj["greedy_dev"][0]["set"], "first_pick_real": rp["greedy_dev"][0]["set"],
        "g_un_own": g_un}
R["AUDIT_read_half_holds"] = sum(R["audit"][t]["remaining8_read"] < 0.25 for t in REPLAY) >= 2

# Diff against the build files
res = json.load(open(D / "results.json"))
aus = json.load(open(D / "audit_summary.json"))
sf = res["status_frozen"]
diffs = {}
for t in REPLAY:
    diffs[t + " share"] = R["s1"][t]["share"] - sf["shares"][t]
    diffs[t + " nullmax"] = R["s1"][t]["nullmax"] - sf["nullmax"][t]
    diffs[t + " remaining8"] = R["audit"][t]["remaining8_read"] - aus["tails"][t]["read"]["remaining8"]
    diffs[t + " realpair"] = R["audit"][t]["remaining8_realpair"] - aus["tails"][t]["realpair_ref"]["remaining8"]
for t in CF:
    diffs[t + " specG"] = R["specificity"][t]["G"] - sf["specificity"][t]["G"]
diffs["seed mean"] = R["seed_level"]["mean"] - sf["seed_level"]["mean"]
diffs["seed low"] = R["seed_level"]["low"] - sf["seed_level"]["low"]
diffs["midterm a"] = mid["real_T1_share"] - res["midterm"]["a_share_real_T1"]
R["diff_vs_build"] = diffs
R["max_abs_diff"] = max(abs(v) for v in diffs.values())
R["status_matches_build"] = (R["status"] == sf["status_before_skeptics"]) and ({t: R["s1"][t]["seed"] for t in REPLAY} == sf["seeds"])

json.dump(R, open(Path(__file__).with_name("rebuild.json"), "w"), indent=1)
f = lambda x: "%.4f" % x
print("midterm a real_T1 share", f(mid["real_T1_share"]), "| nulls 0-4 max |share|", f(mid["nullmax"]), "| s5 read", f(mid["share"]))
for t in REPLAY:
    c = R["s1"][t]
    print(t, "pick", c["pick"], "A-margin", "%.5f" % c["A_margin_vs_2nd"], "share", f(c["share"]), "CI", [f(x) for x in c["prompt_ci"]],
          "nullmax", f(c["nullmax"]), "real_T1", f(c["real_T1_share"]), "->", c["seed"])
print("seed-level mean", f(R["seed_level"]["mean"]), "t95", f(R["seed_level"]["low"]), f(R["seed_level"]["high"]))
for t in CF:
    s = R["specificity"][t]
    print("specificity", t, s["pick"], "G", "%.5f" % s["G"], "limit", "%.5f" % R["specificity"]["limit"], "pass", s["pass"])
print("STATUS (frozen rule, own code):", R["status"], "| matches build:", R["status_matches_build"])
for t in REPLAY:
    print("BLIND", t, " ".join(r + ":" + f(v["share"]) + "/" + f(v["nullmax"]) + ("*" if v["pass"] else "") for r, v in R["BLIND"][t].items()))
print("BLIND holds:", R["BLIND_holds"])
for t in REPLAY:
    a = R["audit"][t]
    print("AUDIT", t, "read cut leaves", f(a["remaining8_read"]), "| real-pair cut leaves", f(a["remaining8_realpair"]),
          "| set==inj greedy_k8", a["sets_equal"], "| first pick read/real", a["first_pick_read"], a["first_pick_real"])
print("AUDIT-BLIND read half holds:", R["AUDIT_read_half_holds"])
print("max |own - build| over %d cells: %.2e" % (len(diffs), R["max_abs_diff"]))
