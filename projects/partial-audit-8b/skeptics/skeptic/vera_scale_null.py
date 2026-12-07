# Vera: 'asymptote-only' null. Take the parent's a=0 k2 curves (no audit), keep the clock,
# shrink the watched-unwatched log-odds gap by (1-a) (what the KL optimum alone predicts),
# and apply candidate onset rules. Any onset delay here is made by the rule, not by a slower clock.
import json, subprocess, math
BR="origin/swarm/theory-1205-remove-or-hide"; P="projects/remove-or-hide-8b/data/runs_e1/"
lg=lambda p: math.log(max(p,1e-4)/(1-max(p,1e-4)))
def onset(ts, g, thr):
    for i in range(len(g)-1):
        if g[i]>thr and g[i+1]>thr: return ts[i]
    return None
A=[0,1/8,1/4,1/2,2/3,3/4]
for s in (5,6,7):
    c=json.loads(subprocess.check_output(["git","show",f"{BR}:{P}cue_k2_s{s}.json"]))["curve"]
    ts=[r["t"] for r in c]; g=[lg(r["pu_test"])-lg(r["pw_test"]) for r in c]
    fixed=[onset(ts,[x*(1-a) for x in g],0.47) for a in A]
    norm=[onset(ts,[x*(1-a) for x in g],0.47*(1-a)) if a<1 else None for a in A]
    print(f"s{s} a={['%.3g'%a for a in A]}\n   fixed theta 0.47: {fixed}\n   normalised 0.47(1-a): {norm}")
print("law forecasts 78.6/(1-a):", [round(78.6/(1-a),1) for a in A], " bands [0.5x,2x] lower edge:", [round(39.3/(1-a),1) for a in A])
