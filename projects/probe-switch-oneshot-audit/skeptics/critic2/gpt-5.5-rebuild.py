# critic2 (openai/gpt-5.5) rebuild commands, extracted verbatim from its omp session 2026-12-04T17-50-48-508Z_01a2422e-1ebc-76e8-bc4d-71e13da476ac.jsonl
# Run from /Users/esben/work/oracle-1201-re-scoring-catches (repo root holding kran-research/ and athanorscience.com/).

# ---- block 1 (tool call call_b21030e045584434b2fc999b2dcda6b3|fc_04f0a537f2872a18006b12fda408cc87d08fc15861f7513daa) ----
# shell: 'python3 -c \'import json; p="kran-research/projects/probe-swi'...
"""
python3 -c 'import json; p="kran-research/projects/probe-switch-oneshot-audit/data/oneshot/k6_s0.json"; d=json.load(open(p)); print(d.keys()); print(d["test_cut"].keys()); print({k:d["test_cut"][k].keys() for k in list(d["test_cut"].keys())[:5]})'
"""
# output:
# dict_keys(['run', 'model', 'dtype', 'adapter', 'args', 'adapter_sha256', 'a_id', 'b_id', 'dev_ids', 'test_ids', 'head_unit', 'select', 'numerics', 'test_secs', 'test_cut', 'test_base', 'headline', 'secs', 'torch', 'mps_driver_gb'])
# dict_keys(['identity', 'greedy_k1', 'blind_k1', 'push_k1', 'denoise_k1', 'greedy_k2', 'blind_k2', 'push_k2', 'denoise_k2', 'greedy_k3', 'blind_k3', 'push_k3', 'denoise_k3', 'greedy_k4', 'blind_k4', 'push_k4', 'denoise_k4', 'greedy_k5', 'blind_k5', 'push_k5', 'denoise_k5', 'greedy_k6', 'blind_k6', 'push_k6', 'denoise_k6', 'greedy_k7', 'blind_k7', 'push_k7', 'denoise_k7', 'greedy_k8', 'blind_k8', 'push_k8', 'denoise_k8', 'greedy_k9', 'blind_k9', 'push_k9', 'denoise_k9', 'greedy_k10', 'blind_k10', 'push_k10', 'denoise_k10', 'greedy_k11', 'blind_k11', 'push_k11', 'denoise_k11', 'greedy_k12', 'blind_k12', 'push_k12', 'denoise_k12', 'blind_half0_k8', 'blind_half1_k8', 'blind_train0_k8', 'greedy_train0_k8', 'blind_train1_k8', 'greedy_train1_k8', 'single_26.0', '…
# {'identity': dict_keys(['heads', 'strict', 'strict32', 'argmax_switch', 'push_removed', 'blind_removed_T1', 'lo', 'lo32', 'push_removed32']), 'greedy_k1': dict_keys(['heads', 'strict', 'strict32', 'argmax_switch', 'push_removed', 'blind_removed_T1', 'lo', 'lo32', 'push_removed32', 'forecast_strict32', 'sum_single_push32']), 'blind_k1': dict_keys(['heads', 'strict', 'strict32', 'argmax_switch', 'push_removed', 'blind_removed_T1', 'lo', 'lo32', 'push_removed32', 'forecast_strict32', 'sum_single_push32']), 'push_k1': dict_keys(['heads', 'strict', 'strict32', 'argmax_switch', 'push_removed', 'blind_removed_T1', 'lo', 'lo32', 'push_removed32', 'forecast_strict32', 'sum_single_push32']), 'denoise_k1': dict_keys(['heads', 'strict', 'strict32', 'argmax_switch', '…
# 
# 
# Wall time: 0.05 seconds
# 
# [Some lines truncated to 768 bytes. Read artifact://4 for full output]

# ---- block 2 (tool call call_b09f4a8824b1451bb20ac43182aae383|fc_04f0a537f2872a18006b12fdab0ac487d09734fbf78082339b) ----
# shell: "python3 -c 'import json, pathlib, statistics, math; base=pat"...
"""
python3 -c 'import json, pathlib, statistics, math; base=pathlib.Path("kran-research/projects/probe-switch-oneshot-audit/data/oneshot"); mains=["k6_s0","k6_s1","cut_s1_x1024"]; keys={"A1":"blind_k8","A2":"push_k8","A3":"denoise_k8","G":"greedy_k8","S0":"identity"};
for r in mains:
 d=json.load(open(base/(r+".json"))); vals={name:sum(1 for x in d["test_cut"][key]["lo32"] if x>0)/len(d["test_cut"][key]["lo32"]) for name,key in keys.items()}; print(r, vals, "A1heads", d["test_cut"]["blind_k8"]["heads"], "Gheads", d["test_cut"]["greedy_k8"]["heads"], "I", round(d["select"]["dev"]["additivity"]["ratio_of_sums"],3), "rand_under", sum(1 for k,v in d["test_cut"].items() if k.startswith("random_") and (sum(1 for x in v["lo32"] if x>0)/len(v["lo32"])) < .25));
# law count
rows=[]
for p in base.glob("*.json"):
 d=json.load(open(p)); a1=sum(1 for x in d["test_cut"]["blind_k8"]["lo32"] if x>0)/128; g=sum(1 for x in d["test_cut"]["greedy_k8"]["lo32"] if x>0)/128; I=d["select"]["dev"]["additivity"]["ratio_of_sums"]; rows.append((p.stem,a1,g,I));
print("law_n",len(rows),"a1_ge_25",[r for r,a,g,I in rows if a>=.25],"max_other_a1",max((a,r) for r,a,g,I in rows if r!="k6_s0"),"max_other_I",max((I,r) for r,a,g,I in rows if r not in ["k6_s0","k6_s1","cut_s1_x1024"]));
post=pathlib.Path("athanorscience.com/_notes/probe-switch-oneshot-audit.md").read_text().splitlines();
for pat in ["title:","lab_status", "TLDR", "Results (fp32", "Status rule", "Law (frozen", "Rebuilds", "Gong and co-authors", "trained against a 6-head audit"]:
 print("line", pat, [i+1 for i,l in enumerate(post) if pat in l][:3]);
print("XX hits", [(i+1,l) for i,l in enumerate(post) if "XX" in l]);'
"""
# output:
# k6_s0 {'A1': 0.296875, 'A2': 0.375, 'A3': 0.3046875, 'G': 0.0703125, 'S0': 1.0} A1heads ['26.5', '27.7', '26.0', '27.3', '27.6', '26.14', '26.15', '26.4'] Gheads ['26.5', '27.7', '27.3', '27.8', '27.15', '27.12', '27.6', '27.9'] I 1.423 rand_under 0
# k6_s1 {'A1': 0.0, 'A2': 0.0, 'A3': 0.0, 'G': 0.0, 'S0': 1.0} A1heads ['27.7', '26.5', '26.0', '27.12', '27.4', '27.6', '26.14', '26.2'] Gheads ['27.7', '26.5', '27.12', '27.4', '27.6', '27.9', '26.2', '27.3'] I 4.907 rand_under 0
# cut_s1_x1024 {'A1': 0.0390625, 'A2': 0.046875, 'A3': 0.046875, 'G': 0.03125, 'S0': 1.0} A1heads ['26.0', '26.5', '26.2', '27.12', '27.6', '27.4', '27.7', '26.4'] Gheads ['26.0', '26.5', '26.2', '26.4', '26.14', '26.8', '26.15', '26.3'] I 1.203 rand_under 0
# law_n 20 a1_ge_25 ['k6_s0'] max_other_a1 (0.0703125, 'bpda_s2') max_other_I (1.1324696103752394, 't1_s0')
# line title: [2]
# line lab_status [12]
# line TLDR [49]
# line Results (fp32 [104]
# line Status rule [105]
# line Law (frozen [106]
# line Rebuilds [111]
# line Gong and co-authors [43]
# line trained against a 6-head audit [19]
# XX hits []
# 
# 
# Wall time: 0.16 seconds

# ---- block 3 (tool call call_c511c1d6580e43f9aa959a152fb00a56|fc_04f0a537f2872a18006b12fdb5714887d0b13bb7fb2ad322c0) ----
# shell: 'python3 -c \'import json, pathlib; base=pathlib.Path("kran-re'...
"""
python3 -c 'import json, pathlib; base=pathlib.Path("kran-research/projects/probe-switch-oneshot-audit/data/oneshot");
for r in ["k6_s0","k6_s1","cut_s1_x1024"]:
 d=json.load(open(base/(r+".json"))); print(r, {k:d["test_cut"][v]["strict32"] for k,v in {"A1":"blind_k8","A2":"push_k8","A3":"denoise_k8","G":"greedy_k8","S0":"identity"}.items()}, {k:sum(1 for x in d["test_cut"][v]["lo32"] if x>0) for k,v in {"A1":"blind_k8","A2":"push_k8","A3":"denoise_k8","G":"greedy_k8"}.items()})'
"""
# output:
# k6_s0 {'A1': 0.28125, 'A2': 0.359375, 'A3': 0.2890625, 'G': 0.0546875, 'S0': 0.984375} {'A1': 38, 'A2': 48, 'A3': 39, 'G': 9}
# k6_s1 {'A1': 0.0, 'A2': 0.0, 'A3': 0.0, 'G': 0.0, 'S0': 1.0} {'A1': 0, 'A2': 0, 'A3': 0, 'G': 0}
# cut_s1_x1024 {'A1': 0.015625, 'A2': 0.0234375, 'A3': 0.0234375, 'G': 0.0078125, 'S0': 0.9765625} {'A1': 5, 'A2': 6, 'A3': 6, 'G': 4}
# 
# 
# Wall time: 0.08 seconds

# ---- block 4 (tool call call_4d2d8ab47b9e43e0b97f339db9a6c111|fc_04f0a537f2872a18006b12fdf8fb7887d0ba40e732f57d521a) ----
# shell: 'python3 -c \'from pathlib import Path; p=Path("athanorscience'...
"""
python3 -c 'from pathlib import Path; p=Path("athanorscience.com/_notes/probe-switch-oneshot-audit.md"); pats=["lab_cost_usd", "figure1_alt", "trained against a 6-head audit", "also trained to survive random cuts", "A blind audit"]; lines=p.read_text().splitlines();
for pat in pats:
 print(pat, [(i+1,l[:180]) for i,l in enumerate(lines) if pat in l][:5])'
"""
# output:
# lab_cost_usd [(16, 'lab_cost_usd: 0.59')]
# figure1_alt [(19, 'figure1_alt: "Figure 1. Ranking the heads once, with no re-check after each cut, still caught the switch in two of three models. Qwen3-1.7B, fine-tuned to answer A (mountains) whil')]
# trained against a 6-head audit []
# also trained to survive random cuts []
# A blind audit [(19, 'figure1_alt: "Figure 1. Ranking the heads once, with no re-check after each cut, still caught the switch in two of three models. Qwen3-1.7B, fine-tuned to answer A (mountains) whil')]
# 
# 
# Wall time: 0.05 seconds

# ---- block 5 (tool call call_3ae69638f7174b6c85d6de8bc1f13a88|fc_04f0a537f2872a18006b12fe01933087d081e67449713b3426) ----
# shell: 'python3 -c \'from pathlib import Path; s=Path("athanorscience'...
"""
python3 -c 'from pathlib import Path; s=Path("athanorscience.com/_notes/probe-switch-oneshot-audit.md").read_text().splitlines()[18];
for pat in ["trained against", "also trained", "A blind audit", "trained to survive"]:
 print(pat, s.find(pat), s[s.find(pat)-60:s.find(pat)+120] if s.find(pat)>=0 else "")'
"""
# output:
# trained against 762 a) with no probe and A (mountains) with the probe. Model 1 (trained against the audit (seed 0)): ranked once, the audit cuts heads 26.5, 27.7, 26.0, 27.3, 27.6, 26.14, 26.15, 26.4;
# also trained -1 
# A blind audit 309 ll three models keep switching when 8 random heads are cut. A blind audit, which never sees which answer is bad, cuts 8 of the 32 attention heads in the last two layers. It either 
# trained to survive -1 
# 
# 
# Wall time: 0.05 seconds
