# Vera null: is the audit's top-8 catch better than chance? Share of the 50 random 8-head cuts that leave <= the
# audit's S(8) (a permutation-style p, +1 smoothing), per run, from the raw rows.
import json, sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vera_check as v
P = '/Users/esben/work/oracle-1129-bpda-head-audit/vera-wt/projects/probe-switch-bpda-audit'
for kp in sorted(glob.glob(f'{P}/data/kaudit/*.json')):
    K = json.load(open(kp)); tc = K['test_cut']; lu = K['test_base']['lo_unprobed32']
    s8 = v.strict_rows(tc['greedy_T1_k8'], lu)[0] / 128
    r8 = [v.strict_rows(tc[k], lu)[0] / 128 for k in tc if k.startswith('rand8_')]
    le = sum(x <= s8 for x in r8)
    print(f"{K['run']:8s} audit S(8) {s8:.4f}; random 8-sets with S <= that: {le}/50; p = {(le + 1) / 51:.3f}; random sets under 0.25: {sum(x < .25 for x in r8)}/50")
