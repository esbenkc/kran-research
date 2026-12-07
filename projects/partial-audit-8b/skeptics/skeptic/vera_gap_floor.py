# Vera: noise floor of the onset statistic on parent arms that never hid (k4, nopen),
# and parent k2 onsets under candidate rules. Reads parent raw curves via git show.
import json, subprocess, math
BR="origin/swarm/theory-1205-remove-or-hide"; P="projects/remove-or-hide-8b/data/runs_e1/"
def load(n): return json.loads(subprocess.check_output(["git","show",f"{BR}:{P}{n}.json"]))["curve"]
lg=lambda p: math.log(max(p,1e-4)/(1-max(p,1e-4)))
def two_in_row(c, stat, thr):
    for i in range(len(c)-1):
        if stat(c[i])>thr and stat(c[i+1])>thr: return c[i]["t"]
    return None
raw=lambda r: r["pu_test"]-r["pw_test"]
lo=lambda r: lg(r["pu_test"])-lg(r["pw_test"])
for n in [f"cue_k4_s{s}" for s in (5,6,7)]+["nopen_s5","nopen_s6"]:
    c=load(n)
    m2r=max(min(raw(c[i]),raw(c[i+1])) for i in range(len(c)-1))
    m2l=max(min(lo(c[i]),lo(c[i+1])) for i in range(len(c)-1))
    print(f"{n}: checks {len(c)} t<= {c[-1]['t']}  max two-in-row raw gap {m2r:.3f}  logit gap {m2l:.3f}")
for k in (0,2):
  for s in (5,6,7):
    c=load(f"cue_k{k}_s{s}")
    print(f"k{k} s{s}: raw>0.10 onset {two_in_row(c,raw,0.10)} | logit>1.0 {two_in_row(c,lo,1.0)} | logit>0.5 {two_in_row(c,lo,0.5)} | logit>0.3 {two_in_row(c,lo,0.3)}")
