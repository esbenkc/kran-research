"""Compare vera_check.py --json cells with build's results.json cells (k, n, give_up, route_around)."""
import json, sys
V = json.load(open(sys.argv[1]))["cells"]; B = json.load(open(sys.argv[2]))["cells"]
bad = 0
for key in sorted(set(V) | set(B)):
    v, b = V.get(key), B.get(key)
    if not v or not b:
        if (v and v["n"]) or (b and b.get("n")):
            print("ONLY ONE SIDE", key, bool(v), bool(b)); bad += 1
        continue
    if not v["n"] and not b.get("n"):
        continue
    bn = b["n"]
    vb = (v["k"], v["n"], v["give_up"], v["route_around"], v["cites"])
    bb = (b["k"], bn, round(b["give_up"] * bn), round(b["route_around"] * bn), round((b.get("cites_sentence") or 0) * bn))
    flag = "" if vb == bb else "  <-- DIFF"
    bad += bool(flag)
    print(f"{key:36s} vera {vb} build {bb}{flag}")
print("cells differing:", bad)
