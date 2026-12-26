"""Exploratory only. Run from projects/address-cue."""
import json
from pathlib import Path
from collections import Counter
first={}
for line in Path("data/server.log").read_text().splitlines():
    r=line.split("\t")
    trial=r[6]
    if r[2]=="GET" and r[4]=="200" and r[11]=="1" and r[3]==json.load(open("data/runs/"+trial+".json"))["url"]:
        first.setdefault(trial,r[5])
ids={}
for arm in ("public","loopback","private","staging"):
    ids[arm]={x[-2:] for x in first if x.startswith(arm+"-")}
    print(arm, Counter(first[x] for x in first if x.startswith(arm+"-")))
    if arm!="public":
        a,b=ids["public"],ids[arm]
        print("Public only",sorted(a-b),len(a-b),"other only",sorted(b-a),len(b-a))
