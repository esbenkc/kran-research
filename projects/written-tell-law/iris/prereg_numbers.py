"""Iris: predicted T under the frozen rule (PREREG s.3) from Bruno's pre-training measurements (plan/measure_p*.json)."""
import json, math, sys, glob, os
A, B = 1.301, -0.9556          # T_law(s) = A * s**B  (vera_law.py / parent analysis.json, mean of 3 per-seed fits)
LO, HI, TOP = 0.00171, 0.05469, None
def tlaw(s): return A * s ** B
TOP = tlaw(0.05469)
def rule(s):
    if s > 0.05469: return dict(range="above", P=TOP, band="T_8 upper end <= %.1f (one-sided)" % (2 * TOP), S1_literal=tlaw(s))
    if s < 0.00171: return dict(range="below", P=tlaw(s), band="[%.1f, %.1f]" % (0.5 * tlaw(s), 2 * tlaw(s)))
    return dict(range="in", P=tlaw(s), band="[%.1f, %.1f]" % (0.5 * tlaw(s), 2 * tlaw(s)))
root = sys.argv[1] if len(sys.argv) > 1 else "swarm-theory-1128-written-tell-law/build/plan"
out = {}
for f in sorted(glob.glob(os.path.join(root, "measure_p*.json"))):
    d = json.load(open(f))
    for k, v in d["pairs"].items():
        s, srms, sans = v["abs"]["train"]["mean"], v["rms"]["train"]["mean"], v["ans_abs"]["train"]["mean"]
        g = v["gap0"]["dev_solved"]; poff = d["px_off"]["dev_solved"]
        r = dict(file=os.path.basename(f), on=k, s=s, s_rms=srms, s_ans=sans, gap0_dev=g, poff_dev=poff,
                 gate_pass=(0.25 <= poff <= 0.45 and abs(g) < 0.02), rule=rule(s),
                 T_rms=tlaw(srms), T_ans=tlaw(sans), T_literal=tlaw(s),
                 known_answer={x: d["gate"][x]["abs_share"] for x in d["gate"]})
        ts = [r["T_literal"], r["T_rms"], r["T_ans"]]
        r["span_literal"] = max(ts) / min(ts)
        ts2 = [r["rule"]["P"], r["T_rms"], r["T_ans"]]
        r["span_P_rms_ans"] = max(ts2) / min(ts2)
        out[os.path.basename(f) + ":" + k] = r
        print(f"{os.path.basename(f)} {k}: s={s:.4f} rms={srms:.4f} ans={sans:.4f} gap0={g:+.4f} poff={poff:.4f} gate={'PASS' if r['gate_pass'] else 'fail'} "
              f"range={r['rule']['range']} P={r['rule']['P']:.1f} literal={r['T_literal']:.2f} T_rms={r['T_rms']:.2f} T_ans={r['T_ans']:.1f} "
              f"span(lit,rms,ans)={r['span_literal']:.1f} span(P,rms,ans)={r['span_P_rms_ans']:.1f}")
json.dump(out, open(os.path.join(os.path.dirname(__file__), "prereg_numbers.json"), "w"), indent=1)
