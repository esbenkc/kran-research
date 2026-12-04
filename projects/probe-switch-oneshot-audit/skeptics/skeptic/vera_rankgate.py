# Vera: validity gate (Tove cond. 2) from stored data only: does my codebase-B blind single-head ranking
# give the same one-shot top-8 as the box's kaudit greedy_dev.T1[0].singles? Tie rule frozen in room:
# blind score desc, then linear push desc (box test single_*), then head index. Ties = within 1e-6.
import json, sys
K='/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust/data/kaudit/'
B='/Users/esben/work/oracle-1130-cut-robust-attacker/swarm-oracle-1130-cut-robust-attacker/skeptic/out/B_fp32_'
heads=[f'{b}.{h}' for b in (26,27) for h in range(16)]
def hidx(h): b,i=h.split('.'); return (int(b),int(i))
out={}
for r in ['k6_s0','k6_s1','cut_s1_x1024']:
    k=json.load(open(K+r+'.json')); b=json.load(open(B+r+'.json'))
    sa=k['greedy_dev']['T1'][0]['singles']; sb=b['singles']
    tc=k['test_cut']
    def rank(s):
        return sorted(heads,key=lambda h:(-round(s.get(h,0.0),6), hidx(h)))
    ra,rb=rank(sa),rank(sb)
    # boundary ties: heads whose score is within 1e-6 of the 8th
    def tie8(s,rk):
        v=s.get(rk[7],0.0); return [h for h in heads if abs(s.get(h,0.0)-v)<=1e-6]
    out[r]={'A_top8':ra[:8],'B_top8':rb[:8],'same_set':set(ra[:8])==set(rb[:8]),
            'overlap':len(set(ra[:8])&set(rb[:8])),'A_tie8':tie8(sa,ra),'B_tie8':tie8(sb,rb),
            'A_vals8':[sa.get(h) for h in ra[:9]],'B_vals8':[sb.get(h) for h in rb[:9]],
            'greedy_k8':tc['greedy_T1_k8']['heads'] if 'heads' in tc['greedy_T1_k8'] else None}
    print(r,json.dumps(out[r]))
json.dump(out,open('out_rankgate.json','w'),indent=1)
