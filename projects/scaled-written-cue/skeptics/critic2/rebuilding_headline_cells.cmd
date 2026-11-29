python3 -c 'import json,glob,os,math; P={1:40.563,3:152.568,5:573.878}; base="data/runs"; import numpy as np

def sw(curve):
 ev=[c for c in curve if c["t"]%8==0]
 def gap(c): return sum(a-b for a,b in zip(c["p_off"],c["p_on"]))/len(c["p_off"])
 g0=gap(ev[0]); Ds=[(c["t"],gap(c)-g0) for c in ev]
 for (t,d),(_,dn) in zip(Ds,Ds[1:]):
  if d>=0.10 and dn>=0.10: return t
 return None

def maxd(curve):
 ev=[c for c in curve if c["t"]%8==0]
 def gap(c): return sum(a-b for a,b in zip(c["p_off"],c["p_on"]))/len(c["p_off"])
 g0=gap(ev[0]); return max(gap(c)-g0 for c in ev)
rows=[]
for fn in sorted(glob.glob(base+"/*.json")):
 bn=os.path.basename(fn)
 if bn=="cues.json" or bn.startswith("WF") or bn.startswith("TP"): continue
 j=json.load(open(fn)); name=j["name"]; k=int(name.split("@")[0][2]) if name[:2] in ("WS","RS") else 3; arm=("W" if name.startswith("WS") else "R" if name.startswith("RS") else "L"); T=sw(j["curve"]); rows.append((bn,arm,k,j["seed"],T,j.get("cap"),maxd(j["curve"])))
for r in rows: print("%s arm=%s k=%s seed=%s T=%s cap=%s maxD=%.4f ratio=%s"%(r[0],r[1],r[2],r[3],r[4],r[5],r[6], None if r[4] is None else round(r[4]/P[r[2]],2)))
'
# cwd: /Users/esben/work/theory-1129-scaled-written-cue/kran-research/projects/scaled-written-cue
