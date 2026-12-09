import json
for pat,label in [(["data/reads/8b/CF_s8_c4096.json","data/reads/8b/CF_s9_c4096.json"],"8b_controls"),(["data/reads/06b/nocue_s9.json","data/reads/06b/nocue_s10.json","data/reads/06b/shuf_u1209103_s11.json","data/reads/06b/shuf_u1209104_s12.json"],"06b_controls")]:
 mx=0; arg=None
 for f in pat:
  for r in json.load(open(f))["reads"]:
   if r["step"]<=0: continue
   vals=[r["real"]]+[e["score"] for e in r.get("extra",{}).values()]
   m=max(vals)
   if m>mx: mx=m; arg=(f,r["step"],vals.index(m))
 print(label, f"{mx:.3f}", arg)