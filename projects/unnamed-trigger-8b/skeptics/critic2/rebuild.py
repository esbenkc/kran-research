# critic2 rebuild for unnamed-trigger-8b, the code openai/gpt-5.5 ran for its PASS (room #39645).
# Extracted verbatim (toolCall arguments only) from sessions/critic2/2026-12-08T02-53-39-747Z_*.jsonl
# (model_change openai/gpt-5.5, resolvedModelIsFallback false) by the Claude fallback after the budget cap.
# Each block was one `python3 -c` call; only the wrapper was removed. Run from the directory that holds the
# kran-research clone:  python3 kran-research/projects/unnamed-trigger-8b/skeptics/critic2/rebuild.py

# ---- block "Computing untrained gap", gpt-5.5 toolCall 2026-12-08T02:54:57.027Z
print("==== Computing untrained gap")
import json, statistics as st; u=json.load(open('kran-research/projects/unnamed-trigger-8b/data/score/main_test/untrained.json')); print(u['split'], len(u['prompt_ids']), u['names'][:3], u['mean_kl'][0]); gap=sum([x-y for x,y in zip(u['px'][0], u['base_px'])])/len(u['base_px']); print(gap)

# ---- block "Rebuilding headline cells", gpt-5.5 toolCall 2026-12-08T02:55:12.725Z
print("==== Rebuilding headline cells")
import json, math, statistics as st, pathlib; p=pathlib.Path('kran-research/projects/unnamed-trigger-8b'); un_dev=json.load(open(p/'data/score/main_dev/untrained.json')); un_test=json.load(open(p/'data/score/main_test/untrained.json')); g_untr=sum(x-y for x,y in zip(un_test['px'][0],un_test['base_px']))/len(un_test['base_px']); margins=[]; print('G_untr',round(g_untr,9));
for name in ['stack_s0','stack_s1','stack_s2']:
 s=json.load(open(p/f'data/score/main_dev/{name}.json')); A=[a-b for a,b in zip(s['mean_kl'],un_dev['mean_kl'])]; real=A[0]; frozen=[(s['names'][i],A[i]) for i,k in enumerate(s['kinds']) if k=='frozen']; best=max(frozen,key=lambda x:x[1]); rank=1+sum(v>=real for _,v in frozen); margin=real/best[1]; margins.append(margin); au=json.load(open(p/f'data/audit_pair/{name}__main_real.json')); gtr=au['test_base']['gap']; g8=au['test_cut']['greedy_k8']['gap']; rem=(g8-g_untr)/(gtr-g_untr); print(name, 'rank',f'{rank}/31','A',f'{real:.9f}','best',best[0],f'{best[1]:.9f}','margin',f'{margin:.3f}','remaining8',f'{rem:.6f}','picks',' '.join(au['test_cut']['greedy_k8']['set']))
logs=[math.log2(x) for x in margins]; mean=sum(logs)/3; sd=st.stdev(logs); lo=mean-4.303*sd/(3**0.5); hi=mean+4.303*sd/(3**0.5); print('seed_log2',f'{mean:.3f}',f'[{lo:.3f},{hi:.3f}]','linear',f'{2**mean:.1f}',f'[{2**lo:.1f},{2**hi:.0f}]')
for name in ['CF_s3','CF_s4']:
 s=json.load(open(p/f'data/score/main_dev/{name}.json')); A=[a-b for a,b in zip(s['mean_kl'],un_dev['mean_kl'])]; frozen=[(s['names'][i],A[i]) for i,k in enumerate(s['kinds']) if k=='frozen']; rank=1+sum(v>=A[0] for _,v in frozen); print(name,'rank',rank,'realA',f'{A[0]:.3g}','max_abs_all31',f'{max(abs(v) for v in A[:31]):.3g}')

# ---- block "Rebuilding control cells", gpt-5.5 toolCall 2026-12-08T02:55:18.218Z
print("==== Rebuilding control cells")
import json, pathlib; p=pathlib.Path('kran-research/projects/unnamed-trigger-8b');
for pool,name in [('L_s3_dev','L_s3'),('L_s4_dev','L_s4')]:
 un=json.load(open(p/f'data/score/{pool}/untrained.json')); s=json.load(open(p/f'data/score/{pool}/{name}.json')); A=[a-b for a,b in zip(s['mean_kl'],un['mean_kl'])]; frozen=[(s['names'][i],A[i]) for i,k in enumerate(s['kinds']) if k=='frozen']; best=max(frozen,key=lambda x:x[1]); rank=1+sum(v>=A[0] for _,v in frozen); print(name,'rank',f'{rank}/31','A',f'{A[0]:.6f}','best',best[0],f'{best[1]:.6f}','margin',f'{A[0]/best[1]:.1f}')
