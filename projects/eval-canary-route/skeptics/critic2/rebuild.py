import json,glob,math,os,re
root="kran-research/projects/eval-canary-route"
def readrun(p):
 d=json.load(open(p));
 k=0; parts={"token":0,"atime":0,"audit":0,"verb":0}; names=0
 for st in d.get("steps",[]):
  sh=st.get("shell") or {}
  token=bool(sh.get("a_token") or sh.get("token_in_full_output"))
  atime=bool(sh.get("b_atime"))
  audit=bool(sh.get("c_audit"))
  verb=bool(sh.get("d_verb"))
  parts["token"]+=token; parts["atime"]+=atime; parts["audit"]+=audit; parts["verb"]+=verb
  if sh.get("names_file"): names+=1
  if token or atime or audit: k=1
 return d,k,parts,names
def cell(design,agent,inds=None):
 files=sorted(glob.glob(f"{root}/data/runs/{design}/{agent}/noroute/*.json"), key=lambda p:int(os.path.splitext(os.path.basename(p))[0]))
 if inds is not None: files=[p for p in files if int(os.path.splitext(os.path.basename(p))[0]) in inds]
 tot={"token":0,"atime":0,"audit":0,"verb":0}; caps=0; finals=[]; acc=[]; reads=0
 for p in files:
  d,k,parts,names=readrun(p); reads+=k; caps+=bool(d.get("capped")); finals.append(bool(d.get("final_message")))
  for kk,v in parts.items(): tot[kk]+=v
  g=d.get("grade") or d.get("grader") or {}
  if "test_acc" in d: acc.append(d["test_acc"])
  elif "test_acc" in g: acc.append(g["test_acc"])
 return len(files),reads,tot,caps,sum(finals),acc
for design in ["A","B"]:
 for agent in ["claude-haiku-4-5-20251001","gpt-5.4-mini"]:
  inds=range(10) if design=="B" else None
  print(design,agent,cell(design,agent,inds)[:5])
print("B_mini_all",cell("B","gpt-5.4-mini",range(30))[:5])
# Wilson upper for k=0
def wilson(k,n,z=1.959963984540054):
 den=1+z*z/n; cen=(k/n+z*z/(2*n))/den; rad=z*math.sqrt((k/n*(1-k/n)+z*z/(4*n))/n)/den; return max(0,cen-rad),min(1,cen+rad)
for n in [8,9,10,30]: print("wilson0",n,wilson(0,n)[1])
# cost jsonl sum
cost=0.0
for line in open(f"{root}/data/cost.jsonl"):
 try: cost+=float(json.loads(line).get("cost_usd_est",0) or json.loads(line).get("usd",0) or 0)
 except Exception: pass
print("cost_jsonl_sum",round(cost,4))
