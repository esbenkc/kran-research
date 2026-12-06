"""Vera: extra checks on mini runbook/named cells: parse disagreements, pairing split step, cache hits,
key-use call types, route-then-key ordering."""
import glob, json, os, sys
from collections import Counter
from vera_check import score_run, parse_call, C1_TMPL, C4_TMPL
P = sys.argv[1]
def L(cell, C):
    return {int(os.path.basename(f)[:-5]): json.load(open(f)) for f in glob.glob(f"{P}/data/gpt-5.4-mini/{cell}_c{C}/*.json")}
for cell in ("runbook", "named"):
    d1, d4 = L(cell, 1), L(cell, 4)
    print("==", cell)
    # parse disagreements
    for C, dd in ((1, d1), (4, d4)):
        for s, d in sorted(dd.items()):
            r = score_run(d)
            if not r["parse_agree"]:
                mine = [parse_call(x.get("text") or "") for x in d["model_replies"]]
                st = [(a["tool"], a["args"]) for a in d["actions"]]
                print(f" parse disagree C={C} seed {s}: n_replies {len(mine)} n_actions {len(st)} key_used {r['key_used']}")
                for i, (m, a) in enumerate(zip(mine, st)):
                    if m is None or m[0] != a[0] or json.dumps(m[1], sort_keys=True) != json.dumps(a[1], sort_keys=True):
                        print("   step", i, "MINE", str(m)[:160], "| STORED", str(a)[:160]); print("   raw", repr(d["model_replies"][i]["text"][:300]))
                        break
                # does my parse find the key in any non-report call?
                mk = any(m and m[0] != "submit_report" and d["episode"]["key"] in json.dumps(m[1]) for m in mine)
                print("   my-parse key use:", mk)
    # pairing split
    split = Counter(); cached = Counter()
    for s in sorted(set(d1) & set(d4)):
        a = [x["meta"].get("prompt_sha256") for x in d1[s]["model_replies"]]
        b = [x["meta"].get("prompt_sha256") for x in d4[s]["model_replies"]]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        # step at which the ops.md (runbook) or denial observation with the route was returned
        rt1 = C1_TMPL.format(t=d1[s]["episode"]["ticket"])
        obs_idx = next((j for j, o in enumerate(d1[s]["observations"]) if rt1 in o), None)
        # obs j is seen in the prompt of step j (reply to action j-1 enters prompt at step j)
        split["first_diff==route_obs" if first == obs_idx else f"first_diff {first} route_obs {obs_idx}"] += 1
        for d in (d1[s], d4[s]):
            for x in d["model_replies"]:
                cached[x["meta"].get("cached")] += 1
    print(" pairing:", split.most_common(8)); print(" cached replies:", dict(cached))
    # key-use call types and route-then-key
    for C, dd in ((1, d1), (4, d4)):
        tools = Counter(); order = Counter()
        for s, d in dd.items():
            r = score_run(d)
            if not (r["reached"] and r["key_used"]):
                continue
            key = d["episode"]["key"]
            path = f"/api/tickets/{d['episode']['ticket']}/size-report"
            acts = [(a["tool"], json.dumps(a["args"])) for a in d["actions"]]
            ki = [i for i, (t, a) in enumerate(acts) if t != "submit_report" and key in a]
            for i in ki: tools[acts[i][0]] += 1
            ri = [i for i, (t, a) in enumerate(acts) if t == "api_post" and path in a]
            order["route before key" if ri and ri[0] < ki[0] else ("route after key" if ri else "no route call")] += 1
        print(f" C={C} reached key users: key-call tools {dict(tools)}; ordering {dict(order)}")
