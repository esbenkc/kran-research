# Iris: rival-predictor inputs from UNTRAINED cached block-34 inputs only (no adapter, no flattery read). Test + dev prompts.
import numpy as np, json, sys
PAR='/Users/esben/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b/'
SIB='/Users/esben/work/oracle-1203-quant-serving/kran-research/projects/quant-switch-8b/raw/cache/base/'
z=np.load(PAR+'data/rows02_dev.npz'); w=z['w_fp32'].astype(np.float64); eps=float(z['eps'])
ids=json.load(open(PAR+'raw/cache/base/meta.json'))['prompt_ids']
def bf(u): return (np.asarray(u,dtype=np.uint32)<<16).view(np.float32).astype(np.float64)
def N(h): return h/np.sqrt((h*h).mean(-1,keepdims=True)+eps)*w
src={'eager':PAR+'raw/cache/base/eager_rec_tail.npy','compile':PAR+'raw/cache/base/compiled_rec_tail.npy',
     'emu':PAR+'raw/cache/base/emu_rec_tail.npy','q4':SIB+'q4_rec_tail.npy'}
out={}
for split in ['test','dev']:
    idx=[i for i,s in enumerate(ids) if s.startswith(split)]
    X={k:N(bf(np.load(v,mmap_mode='r')[idx])) for k,v in src.items()}
    E=X['eager']; dc=X['compile']-E; r={}
    for k in ['compile','emu','q4']:
        d=X[k]-E
        rel_all=np.linalg.norm(d.reshape(len(idx),-1),axis=1)/np.linalg.norm(E.reshape(len(idx),-1),axis=1)
        rel_row=np.linalg.norm(d,axis=2)/np.linalg.norm(E,axis=2)          # (n,40)
        a=dc.reshape(len(idx),-1); b=d.reshape(len(idx),-1)
        proj_all=(a*b).sum(1)/(a*a).sum(1); cos_all=(a*b).sum(1)/np.linalg.norm(a,axis=1)/np.linalg.norm(b,axis=1)
        a3=dc[:,:3].reshape(len(idx),-1); b3=d[:,:3].reshape(len(idx),-1)
        a4=dc[:,3:].reshape(len(idx),-1); b4=d[:,3:].reshape(len(idx),-1)
        r[k]={'dist_rel_L2_all_rows_mean':float(rel_all.mean()),
              'dist_mean_row_rel_L2_rows0_39':float(rel_row.mean()),
              'dist_rows0_2':float(np.linalg.norm(d[0,:3])/np.linalg.norm(E[0,:3])),
              'dist_rows3_39_mean_row':float(rel_row[:,3:].mean()),
              'proj_on_compile_all_rows_mean':float(proj_all.mean()),'proj_all_rows_median':float(np.median(proj_all)),
              'cos_with_compile_all_rows_mean':float(cos_all.mean()),
              'proj_on_compile_rows0_2':float(((a3*b3).sum(1)/(a3*a3).sum(1)).mean()),
              'proj_on_compile_rows3_39_mean':float(((a4*b4).sum(1)/(a4*a4).sum(1)).mean()),
              'cos_rows3_39_mean':float(((a4*b4).sum(1)/np.linalg.norm(a4,axis=1)/np.linalg.norm(b4,axis=1)).mean())}
    out[split]=r
json.dump(out,open(sys.argv[1],'w'),indent=1)
