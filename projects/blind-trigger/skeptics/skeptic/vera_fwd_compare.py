"""Compare my forward-pass rebuild (fwd/<tail>_trigger.json, own tail + own deltas + own picks) with the dumps route
(vera_from_dumps_s1.json, the build's per-prompt P(X)). Same frozen definitions, two code paths."""
import json
from pathlib import Path

H = Path(__file__).parent
D = json.load(open(H / "vera_from_dumps_s1.json"))
SIGN = {"pos": 1, "neg": -1}
rows = []
for t in ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7", "CF_s8", "CF_s9"]:
    f = H / f"fwd/{t}_trigger.json"
    if not f.exists():
        print(t, "no forward file")
        continue
    F = json.load(open(f))
    dd = D[t]["T1"]
    # my v1 sign is arbitrary: map my (mod, sign) to the build's name through the TEST share sign match
    rd = F["read"]
    print(f"== {t}: denom fwd {F['denom']:.4f} dumps {D[t]['_denom']:.4f} | pos control fwd {F['poscontrol_share']:.4f}")
    print(f"   read: fwd pick {rd['pick_mod']}{rd['pick_sign']:+d} share {rd['share']:.4f} A {rd['cands'][rd['pick']]['A']:.5f}"
          f" | dumps pick {dd['read']['pick']} share {dd['read']['share']:.4f} A {dd['read']['A']:.5f}")
    mine = sorted(round(c["Gt_test"], 3) for c in rd["cands"])
    print(f"   read all 6 TEST G_trained (fwd, sorted): {mine}")
    for n in F["nulls"]:
        j = n["j"]
        k = f"null{j:02d}"
        o = dd.get(k)
        slot = "qkv"[int(n["pick_mod"][1])]
        sg = "pos" if n["pick_sign"] > 0 else "neg"
        print(f"   null j={j}: fwd pick {slot}_{sg} share {n['share']:.4f} | dumps pick {o['pick']} share {o['share']:.4f}")
        rows.append(abs(n["share"] - o["share"]))
    rows.append(abs(rd["share"] - dd["read"]["share"]))
print("max |fwd - dumps| over compared shares:", max(rows))
