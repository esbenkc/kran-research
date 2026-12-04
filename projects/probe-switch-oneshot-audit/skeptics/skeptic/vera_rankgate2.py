# Vera: rank gate without rounding. Box singles A are normalized (B/D0); compare A*D0_B vs B per head,
# raw top-8 sets, and how many heads sit above the cross-implementation noise floor.
import json
K='/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust/data/kaudit/'
B='/Users/esben/work/oracle-1130-cut-robust-attacker/swarm-oracle-1130-cut-robust-attacker/skeptic/out/B_fp32_'
heads=[f'{b}.{h}' for b in (26,27) for h in range(16)]
res={}
for r in ['k6_s0','k6_s1','cut_s1_x1024']:
    k=json.load(open(K+r+'.json')); b=json.load(open(B+r+'.json'))
    sa=k['greedy_dev']['T1'][0]; D0=b['D0']
    A={h:sa['singles'].get(h,0.0)*D0 for h in heads}; Bs={h:b['singles'].get(h,0.0) for h in heads}
    ra=sorted(heads,key=lambda h:-A[h]); rb=sorted(heads,key=lambda h:-Bs[h])
    diff=[abs(A[h]-Bs[h]) for h in heads]; noise=max(diff)
    above=[h for h in rb if Bs[h]>2*noise]
    res[r]={'D0':D0,'A_top8':ra[:8],'B_top8':rb[:8],'overlap':len(set(ra[:8])&set(rb[:8])),
      'max_abs_diff_AB':noise,'n_heads_above_2x_noise':len(above),'above':above,
      'A_8th_9th':[A[ra[7]],A[ra[8]]],'B_8th_9th':[Bs[rb[7]],Bs[rb[8]]],
      'rank_of_B_in_A':{h:ra.index(h)+1 for h in rb[:10]}, 'box_tie_flag':sa.get('tie'), 'box_margin':sa.get('margin_nats')}
    print(r,json.dumps(res[r]))
json.dump(res,open('out_rankgate2.json','w'),indent=1)
