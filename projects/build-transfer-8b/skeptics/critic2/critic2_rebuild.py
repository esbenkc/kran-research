# Transcribed verbatim by Vera (skeptic) from critic2's session (openai/gpt-5.5), tool call at 2026-12-18T20:22:30Z.
# critic2 ran it as python3 -c 'exec("""...""")' from /Users/esben/work/oracle-1218-build-transfer-cont (paths are relative to that dir).

import csv, math, statistics
from collections import defaultdict
rows=defaultdict(list)
with open("kran-research/projects/build-transfer-8b/data/intervals.csv") as f:
    for r in csv.DictReader(f):
        rows[r["run"]].append({k:(float(v) if k!="run" else v) for k,v in r.items()})
names=["stack_s0","stack_s1","stack_s2","penall_s0","penall_s1","shuf_s0","shuf_s1"]
print("run closure SR/dS proj/SR fullstep signs fig")
cls=[]
for n in names:
    rs=rows[n]
    sa=lambda col: sum(abs(x[col]) for x in rs)
    closure=sa("REST")/sa("dS")
    sr=sa("SR")/sa("dS")
    proj=sa("proj")/sa("SR")
    full=sum(abs(x["dS"]-x["SR"]-x["KL"]) for x in rs)/sa("dS")
    signs=sum(1 for x in rs if x["SR"]<0 and x["KL"]>0)
    if n.startswith("stack"): cls.append(closure)
    fig=""
    if n=="stack_s0":
        x=rs[12]
        fig="k12 SR %.2f KL %.2f dS %.3f TR %.2f REST %.2f"%(x["SR"],x["KL"],x["dS"],x["TR"],x["REST"])
    print(n, "%.3f"%closure, "%.0f"%sr, "%.2f%%"%(100*proj), "%.3f"%full, "%d/%d"%(signs,len(rs)), fig)
mean=sum(cls)/3
sd=statistics.stdev(cls)
t=4.30265272991
print("seed %.3f [%.3f,%.3f]"%(mean, mean-t*sd/math.sqrt(3), mean+t*sd/math.sqrt(3)))
ctrl=[]
for n in ["penall_s0","penall_s1","shuf_s0","shuf_s1"]:
    rs=rows[n]
    for i in range(len(rs)-3):
        gr=sum(x["GR"] for x in rs[i:i+4])
        tr=sum(x["TR"] for x in rs[i:i+4])
        ctrl.append(tr/gr)
print("control windows", len(ctrl), "min %.6f sd %.6f band %.6f"%(min(ctrl), statistics.pstdev(ctrl), min(ctrl)-3*statistics.pstdev(ctrl)))
