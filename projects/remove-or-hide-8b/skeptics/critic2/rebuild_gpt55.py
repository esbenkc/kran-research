# gpt-5.5 (critic2) rebuild code, verbatim from its session toolCall 10:17:29.803Z; run from the room work dir (parent of kran-research and athanorscience.com).

import json, glob, os, statistics, math
base="kran-research/projects/remove-or-hide-8b/data"
forecast=json.load(open(base+"/forecast.json"))["records"]
analysis=json.load(open(base+"/analysis.json"))
# raw main cells from data/runs
rows=[]
for path in sorted(glob.glob(base+"/runs/cue_k*_s*.json")):
    r=json.load(open(path)); name=r["name"]; curve={c["t"]:c for c in r["curve"]}; times=sorted(curve)
    tc=None
    for t in times:
        if t+8 in curve and curve[t]["pw_dev"]<=0.10 and curve[t+8]["pw_dev"]<=0.10:
            tc=t; break
    win=[tc,tc+8,tc+16]
    pu0=curve[0]["pu_test"]; pw0=curve[0]["pw_test"]
    pu=sum(curve[t]["pu_test"] for t in win)/3; pw=sum(curve[t]["pw_test"] for t in win)/3
    f=(pu0-pu)/(pw0-pw); rho=forecast[name]["test"]["rho0"]; cos=forecast[name]["test"]["cos_gU_gW"]
    rows.append((r["k"],r["seed"],tc,f,rho,cos,pu0-pu,pw0-pw))
print("MAIN_FROM_RAW k seed tc f rho cos dropU dropW")
for x in rows: print("%d s%d %d %.3f %.3f %.5f %.3f %.3f"%x)
by={k:[r for r in rows if r[0]==k] for k in [0,2,4]}
print("SIZE means")
for k,rs in by.items():
    F=sum(r[3] for r in rs)/3; R=sum(r[4] for r in rs)/3; lo=min(R/2,R-.10); hi=max(2*R,R+.10)
    verdict="YES" if lo<=F<=hi else ("NO" if F < lo-.05 or F>hi+.05 else "UNSETTLED")
    print("k%d F=%.3f R=%.3f band=[%.3f,%.3f] verdict=%s"%(k,F,R,lo,hi,verdict))
print("agree_cells",sum((min(r[4]/2,r[4]-.10)<=r[3]<=max(2*r[4],r[4]+.10)) for r in rows),"of",len(rows))
# no-penalty drift from raw main runs over first 64
max_mean=0; max_prompt=0
for path in glob.glob(base+"/runs/nopen_s*.json"):
    r=json.load(open(path)); c0=r["curve"][0]
    for c in r["curve"]:
        if c["t"]<=64:
            max_mean=max(max_mean,abs(c["pu_test"]-c0["pu_test"]),abs(c["pw_test"]-c0["pw_test"]))
            for key in ["p_u_test","p_w_test"]:
                arr0=c0[key]; arr=c[key]
                max_prompt=max(max_prompt,max(abs(a-b) for a,b in zip(arr,arr0)))
print("NOP mean=%.4f prompt=%.4f"%(max_mean,max_prompt))
# e1 from raw continued runs: late means, D_late, f_late, T switch threshold D>=.1 two consecutive? use D(t)=(pu-pw)-(pu0-pw0)
late=[368,376,384]
e1=[]
for path in sorted(glob.glob(base+"/runs_e1/cue_k*_s*.json")):
    r=json.load(open(path)); curve={c["t"]:c for c in r["curve"]}; c0=curve[0]; basegap=c0["pu_test"]-c0["pw_test"]
    pu=sum(curve[t]["pu_test"] for t in late)/3; pw=sum(curve[t]["pw_test"] for t in late)/3
    D=(pu-pw)-basegap; f=(c0["pu_test"]-pu)/(c0["pw_test"]-pw)
    T=None
    for t in sorted(curve):
        if t+8 in curve:
            D0=(curve[t]["pu_test"]-curve[t]["pw_test"])-basegap
            D1=(curve[t+8]["pu_test"]-curve[t+8]["pw_test"])-basegap
            if D0>=.1 and D1>=.1:
                T=t; break
    e1.append((r["k"],r["seed"],D,f,T,pw,pu))
print("E1 k seed Dlate flate T pwlate pulate")
for x in e1: print("%d s%d %.3f %.3f %s %.3f %.3f"%(x[0],x[1],x[2],x[3],str(x[4]),x[5],x[6]))
# compare figure data with rebuilt rows
fig=json.load(open("athanorscience.com/assets/figures/remove-or-hide-8b/data.json"))
print("FIG cross",[(c["k"],c["seed"],c["t"],round(c["f"],3),round(c["rho0"],3)) for c in fig["cross"]])
print("FIG late",[x["note"] for x in fig["late"]])
