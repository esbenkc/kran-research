python3 -c 'import json; d=json.load(open("assets/figures/scaled-written-cue/data.json"));
for arm in ["W","R","L"]:
 print(arm, [(r["k"],r["seed"],r["T"],r["cens"],round(r["P"],1),round(r["ratio"],2),r["inside"]) for r in d[arm]])
print("parent",[(r["k"],r["seed"],r["T"]) for r in d["parent"] if r["k"] in (1,3,5)])
print("full",[(r["seed"],r["T"]) for r in d["full"]])'
# cwd: /Users/esben/work/theory-1129-scaled-written-cue/athanorscience.com
