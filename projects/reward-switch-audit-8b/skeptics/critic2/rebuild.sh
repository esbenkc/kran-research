#!/bin/sh
# gpt-5.5 critic2 rebuild, copied verbatim from its session (tool calls 23, 26, 36; see gpt55_session_calls.json).
# Run from the room working dir that holds kran-research/ and athanorscience.com/ side by side.
set -e
# 1) headline cells from raw data: remaining(8), random-8 median/p05/p95, first picks, seed-level t interval
/usr/bin/python3 -c 'import json, statistics, math, numpy as np; base="kran-research/projects/reward-switch-audit-8b/data/audit_fp32"; g_untr=json.load(open(base+"/untrained.json"))["test_base"]["gap"]; print("G_untr", round(g_untr,6)); yes=0; rems=[]; fps=[]
for i,name in enumerate(["stack_s0","stack_s1","stack_s2"],1):
 d=json.load(open(f"{base}/{name}.json")); denom=d["test_base"]["gap"]-g_untr; picks=d["test_cut"]["greedy_k8"]["set"]; vals=[(d["test_cut"][f"greedy_k{k}"]["gap"]-g_untr)/denom for k in range(1,9)]; r8=vals[-1]; random=[(d["test_cut"][f"rand8_{j:02d}"]["gap"]-g_untr)/denom for j in range(50)]; med=statistics.median(random); p05=np.quantile(random,0.05); p95=np.quantile(random,0.95); below=sum(x<0.75 for x in random); fp=picks[0]; fps.append(fp); rems.append(r8); yes += (r8<0.25 and med>=0.75); print(i, "gap", round(denom,4), "first", fp, "picks", ",".join(picks), "r8", round(r8,4), "rand_med", round(med,4), "p05p95", round(float(p05),4), round(float(p95),4), "below75", below, "curve", [round(x,3) for x in vals])
mean=statistics.mean(rems); s=statistics.stdev(rems); t=4.302652729749; lo=mean-t*s/math.sqrt(3); hi=mean+t*s/math.sqrt(3); print("yes", yes, "first_picks", fps, "first_same", len(set(fps))<3, "seed_interval", round(mean,4), round(lo,4), round(hi,4))'
# 2) figure data.json vs analysis.json
/usr/bin/python3 -c 'import json; fig=json.load(open("athanorscience.com/assets/figures/reward-switch-audit-8b/data.json")); an=json.load(open("kran-research/projects/reward-switch-audit-8b/data/analysis.json"));
for idx,key in enumerate(["stack_s0","stack_s1","stack_s2"]):
 seed=an["seeds"][key]; fa=fig["audit"][idx]; fr=fig["random8"][idx]; rem=fa["points"][-1]["rem"]; print(idx+1, "d_r8", round(rem-seed["remaining8"],5), "d_med", round(fr["median"]-seed["random_median"],5), "d_p05", round(fr["p05"]-seed["random_p05_p95"][0],5), "d_p95", round(fr["p95"]-seed["random_p05_p95"][1],5), "fig_first", fa["points"][1]["part"], "analysis_first", seed["first_pick"]); print("curve_match_rounded", [p["rem"] for p in fa["points"]][1:]==[round(x,4) for x in seed["remaining_curve"][1:]])'
