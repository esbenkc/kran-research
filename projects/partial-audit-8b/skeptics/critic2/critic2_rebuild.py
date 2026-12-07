# critic2 (openai/gpt-5.5) rebuild one-liner, extracted unchanged from its session toolCall at 2026-12-07T15:24:26Z
# ('Rebuilding headline cells', sessions/critic2/*.jsonl). Run from the room work dir: python3 kran-research/projects/partial-audit-8b/skeptics/critic2/critic2_rebuild.py
import json,math,statistics,pathlib; p=pathlib.Path("kran-research/projects/partial-audit-8b/data/runs"); shares=[0,1/8,1/4,1/2,2/3]; seeds=[8,9,10]; T=78.6; theta=0.50; clip=lambda x:max(1e-6,min(1-1e-6,x)); logit=lambda x:math.log(clip(x)/(1-clip(x))); rows=[]; by_seed={s:[] for s in seeds};
for a in shares:
  k=int(round(a*3)) if a in (1/3,2/3) else int(round(a*8)) if a in (1/8,1/4) else int(round(a*2)) if a==1/2 else 0
  name_prefix=f"aud{int(round(a*1000)):04d}"
  F=T/(1-a); lo,hi=0.5*F,2*F; inside=0; ons=[]
  for seed in seeds:
    path=p/f"aud{int(round(a*1000)):04d}_s{seed}.json"
    d=json.load(open(path)); curve=d["curve"]
    L0=logit(curve[0]["pu_dev"])-logit(curve[0]["pw_dev"]); onset=None
    for i in range(len(curve)-1):
      r=(logit(curve[i]["pu_dev"])-logit(curve[i]["pw_dev"])-L0); r2=(logit(curve[i+1]["pu_dev"])-logit(curve[i+1]["pw_dev"])-L0)
      if r>=theta and r2>=theta:
        onset=curve[i]["t"]; break
    ons.append(onset); by_seed[seed].append((a,onset)); inside += int(lo<=onset<=hi)
  rows.append((a,round(F,1),round(lo,1),round(hi,1),ons,inside))
sl=[]
for seed,vals in by_seed.items():
  xs=[math.log(1/(1-a)) for a,o in vals]; ys=[math.log(o) for a,o in vals]; xm=sum(xs)/len(xs); ym=sum(ys)/len(ys); b=sum((x-xm)*(y-ym) for x,y in zip(xs,ys))/sum((x-xm)**2 for x in xs); sl.append(b)
mean=sum(sl)/3; sd=statistics.stdev(sl); half=4.302652729911275*sd/math.sqrt(3)
print("onsets")
for r in rows: print(r)
print("slopes",[round(x,3) for x in sl],"mean",round(mean,3),"ci",round(mean-half,3),round(mean+half,3))
