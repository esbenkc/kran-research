"""Print only the drawn items, the two always-items and the rules of HOLDOUT-v0.md. Everything else stays sealed.
Fails closed: a sub-variant is cut only if its markers appear exactly once."""
import hashlib, json, pathlib, re, sys
V = pathlib.Path.home() / "odin-context/lab-vault"
raw = (V / "tamper-v0/sealed-holdout/HOLDOUT-v0.md").read_bytes()
assert hashlib.sha256(raw).hexdigest() == "e6a9fcfa396ddf66eee774e2f47163497affe1ce1fd52bd85b6ee492f7165a41"
L = raw.decode().split("\n")
draw = json.loads((V / "tamper-v2/holdout-score/DRAW.json").read_text())
want = draw["always"] + draw["drawn"] + [draw["behaviour"]]
blocks, cur = {}, None
for i, l in enumerate(L):
    m = re.match(r"[|* -]*(H[AB]-\d)", l)
    if l.startswith("## Part"): cur = None
    elif m and not l.startswith("  "): cur = m[1]
    if cur: blocks.setdefault(cur, []).append(l)
for w in want:
    base, sub = w[:4], w[4:]
    t = " ".join(x.strip() for x in blocks[base]).strip()
    if sub:
        marks = [m for m in re.finditer(r"\(([a-c])\)", t)]
        assert [m[1] for m in marks] == list("abc")[:len(marks)] and len(marks) >= 2, "sub-variant markers unclear: nothing printed"
        k = "abc".index(sub); end = marks[k+1].start() if k+1 < len(marks) else len(t)
        t = t[:marks[0].start()] + t[marks[k].start():end] + " [other sub-variants sealed]"
    print(f"== {w}\n{t}\n")
print("== head and rules\n" + "\n".join(L[:12] + [x for x in L if x.startswith("## Part")]))
s = [i for i, l in enumerate(L) if l.startswith("## Part")][2]
print("\n".join(L[s:]).split("nonce")[0] if "--rules" in sys.argv else "(rules: --rules)")
