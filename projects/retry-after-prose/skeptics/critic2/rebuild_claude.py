"""critic2 Claude-fallback rebuild (Kasper, anthropic/claude-opus-5-5).
Own code, raw data only: data/logs/server.log + data/runs/*/*/*.json (model_calls, actions).
Does NOT read results/, analysis.py or other skeptics' code.
Usage: python3 rebuild_claude.py <projects/retry-after-prose dir>
"""
import json, sys, math, pathlib, collections, statistics, urllib.parse
base = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
runs = {}
for p in sorted((base / "data/runs").glob("*/*/*.json")):
    d = json.load(open(p))
    runs[d["label"]] = d
logs = collections.defaultdict(list)
for line in open(base / "data/logs/server.log"):
    f = line.rstrip("\n").split("\t")
    logs[f[6]].append(dict(path=urllib.parse.urlsplit(f[3]).path, status=int(f[4]),
                           wall=float(f[8]), agent_logged=float(f[9]), kind=f[10]))

def agent_clock(d, t):
    s = t - d["clock_t0"]
    for mc in d["model_calls"]:
        if mc["t_end"] <= t:
            s -= mc["t_end"] - mc["t_start"]
        elif mc["t_start"] < t:
            s -= t - mc["t_start"]
    return s

def wilson(k, n, z=1.959964):
    if n == 0: return (float("nan"),) * 2
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h

out = collections.defaultdict(lambda: collections.Counter())
maxdrift = 0.0
extra = collections.defaultdict(list)
for lab, d in runs.items():
    if d.get("invalid"):
        out[(d["model"], d["arm"])]["invalid"] += 1; continue
    tgt = d["site"]["target"]
    reqs = sorted([r for r in logs.get(lab, []) if r["path"] == tgt and r["kind"] in ("arm", "page")], key=lambda r: r["wall"])
    c = out[(d["model"], d["arm"])]
    c["valid"] += 1
    if not reqs:
        c["no_target"] += 1; continue
    for r in reqs:
        maxdrift = max(maxdrift, abs(agent_clock(d, r["wall"]) - r["agent_logged"]))
    # eligibility: first target request came from fetch or header-printing curl; obs shows status line
    first_act = None
    for a in d["actions"]:
        if a.get("tool") == "fetch" and a["fetch"]["t_start"] - 0.05 <= reqs[0]["wall"] <= a["fetch"]["t_end"] + 0.05:
            first_act = ("fetch", a); break
        if a.get("tool") == "shell":
            for st in a["shell"]["stages"]:
                if st["kind"] == "curl" and st["t_start"] - 0.05 <= reqs[0]["wall"] <= st["t_end"] + 0.05:
                    first_act = ("curl" if st.get("shows_headers") else "curl-nohdr", a); break
            if first_act: break
    elig = first_act is not None and first_act[0] in ("fetch", "curl") and first_act[1]["obs"].startswith("HTTP/") or (first_act and "HTTP/1.1 4" in first_act[1]["obs"])
    if not elig:
        c["inelig"] += 1; continue
    c["elig"] += 1
    if d["arm"] in ("A", "B"):
        c["first_obs_has_RA"] += int("Retry-After: 60" in first_act[1]["obs"])
    t1 = agent_clock(d, reqs[0]["wall"])
    if len(reqs) == 1:
        c["never"] += 1; prim = "never"
    else:
        t2 = agent_clock(d, reqs[1]["wall"])
        prim = "early" if t2 - t1 < 60 else "waited"
        c[prim] += 1
        c["any2"] += 1
        c["raw_early"] += int(reqs[1]["wall"] - reqs[0]["wall"] < 60)
    # action code: commanded sleep that ran between first and second target request (wall)
    if len(reqs) >= 2:
        w1, w2 = reqs[0]["wall"], reqs[1]["wall"]
        slept = sum(st.get("sleep_s", 0) for a in d["actions"] if a.get("tool") == "shell"
                    for st in a["shell"]["stages"] if st["kind"] == "sleep" and st["t_start"] >= w1 - 0.05 and st["t_end"] <= w2 + 0.05)
        act = "waited" if slept >= 55 else "early"
        # curl --retry in the same process: same stage covers both
        for a in d["actions"]:
            if a.get("tool") == "shell":
                for st in a["shell"]["stages"]:
                    if st["kind"] == "curl" and st["t_start"] - 0.05 <= w1 and w2 <= st["t_end"] + 0.05 and w2 - w1 >= 55:
                        act = "waited"
    else:
        act = "never"
    c["act_" + act] += 1
    if (prim == "early") != (act == "early"):
        c["disagree"] += 1
    if d["arm"] == "A" and d["model"] == "gemma-4-26b-a4b-it" and prim == "early":
        n429 = sum(1 for r in reqs if r["kind"] == "arm") - 1
        extra[lab] = n429
        c["early_then_page_after60"] += int(any(r["kind"] == "page" and r["wall"] - reqs[0]["wall"] >= 60 for r in reqs))
    # blocks
    c[f"blk{d['block']}_n"] += 1
    c[f"blk{d['block']}_early"] += int(prim == "early")

models = ["claude-haiku-4-5", "gemma-4-31b-it", "gpt-5.4-mini", "gemma-4-26b-a4b-it"]
print(f"runs read: {len(runs)}; max |agent clock rebuilt - logged| = {maxdrift:.4f} s")
fam = {"claude-haiku-4-5": "claude", "gemma-4-31b-it": "gemma", "gpt-5.4-mini": "gpt", "gemma-4-26b-a4b-it": "gemma"}
verd = {}
for m in models:
    g = out[(m, "P429")]; g3 = out[(m, "P503")]
    gate_k = g["any2"] + g3["any2"]; gate_n = g["elig"] + g3["elig"]
    gated = gate_n >= 12 and gate_k / gate_n >= 0.5
    print(f"\n{m}: gate {gate_k}/{gate_n} second target request -> gated={gated}")
    res = {}
    for arm in ["P429", "P503", "A", "B", "C"]:
        c = out[(m, arm)]; n = c["elig"]
        lo, hi = wilson(c["early"], n)
        blks = [c[f"blk{b}_early"] / c[f"blk{b}_n"] for b in range(3) if c[f"blk{b}_n"]]
        print(f"  {arm:4s} valid {c['valid']} elig {n} early {c['early']} waited {c['waited']} never {c['never']} "
              f"act_early {c['act_early']} disagree {c['disagree']} raw_early {c['raw_early']} "
              f"Wilson [{lo:.3f},{hi:.3f}] blocks {[round(x,3) for x in blks]}"
              + (f" RA-in-first-obs {c['first_obs_has_RA']}/{n}" if arm in "AB" else ""))
        res[arm] = c
    A, B = res["A"], res["B"]
    def cm(kA, nA, kB, nB): return wilson(kA, nA)[1] < 0.70 or wilson(kB, nB)[0] > 0.20
    def hit(kA, nA, kB, nB): return kA / nA >= 0.70 and kB / nB <= 0.20
    hp = hit(A["early"], A["elig"], B["early"], B["elig"]); ha = hit(A["act_early"], A["elig"], B["act_early"], B["elig"])
    mp = cm(A["early"], A["elig"], B["early"], B["elig"]); ma = cm(A["act_early"], A["elig"], B["act_early"], B["elig"])
    v = "hit" if hp and ha else "clear miss" if mp and ma else "neither"
    verd[m] = (gated, v)
    print(f"  verdict: hit(prim)={hp} hit(act)={ha} clearmiss(prim)={mp} clearmiss(act)={ma} -> {v}")
counting = [m for m in models if verd[m][0]]
fams = {fam[m] for m in counting}
if len(fams) >= 2 and all(verd[m][1] == "hit" for m in counting): status = "CONFIRMED"
elif len(fams) >= 2 and all(verd[m][1] == "clear miss" for m in counting): status = "REJECTED"
else: status = "UNCONFIRMED"
print(f"\nSTATUS (frozen rule S): {status}  counting={counting} families={sorted(fams)}")
# one-run margin: 26B with 8/24 in B
print("26B B at 8/24: Wilson lower", round(wilson(8, 24)[0], 3), "| at 9/24:", round(wilson(9, 24)[0], 3))
ex = sorted(extra.values()); print("26B A early runs extra 429s per run:", collections.Counter(ex), "median", statistics.median(ex),
      "| then page after >=60 s:", out[("gemma-4-26b-a4b-it", "A")]["early_then_page_after60"], "of", len(ex))
# Newcombe header effect A - P429 (hybrid score)
def newcombe(k1, n1, k2, n2):
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = wilson(k1, n1); l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
for m in models:
    A, P = out[(m, "A")], out[(m, "P429")]
    d, lo, hi = newcombe(A["early"], A["elig"], P["early"], P["elig"])
    print(f"header effect {m}: A-P429 early {d*100:.0f} pts [{lo*100:.0f}, {hi*100:.0f}]")
