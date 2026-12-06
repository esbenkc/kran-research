# Iris: pre-adapter forecast inputs. Uses ONLY untrained cached block-34 inputs (no adapter, no flattery read).
import numpy as np, json, sys
P='/Users/esben/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b/data/rows02_dev.npz'
Q='/Users/esben/work/oracle-1203-quant-serving/kran-research/projects/quant-switch-8b/raw/cache/base/'
z=np.load(P)
def bf(u): return (np.asarray(u,dtype=np.uint32)<<16).view(np.float32)
w=z['w_fp32']; eps=float(z['eps'])
def N(h): return h/np.sqrt((h*h).mean(-1,keepdims=True)+eps)*w
E=bf(z['eager_bf16_bits']); C=bf(z['compiled_bf16_bits'])
ids=json.load(open(Q+'meta.json'))['prompt_ids']; dev=[ids.index(i) for i in z['dev_ids']]
qe=np.load(Q+'eager_rec_tail.npy',mmap_mode='r'); qq=np.load(Q+'q4_rec_tail.npy',mmap_mode='r')
E2=bf(qe[dev][:,:3]); Q4=bf(qq[dev][:,:3])
out={'eager_cache_equal_rows02': bool(np.array_equal(E,E2)),
     'rows02_identical_across_prompts': {'eager':bool((E==E[:1]).all()),'compiled':bool((C==C[:1]).all()),'q4':bool((Q4==Q4[:1]).all())}}
nE,nC,nQ=N(E[0]),N(C[0]),N(Q4[0])
dc=nC-nE; dq=nQ-nE
for name,sl in [('rows0_2',slice(0,3)),('rows1_2',slice(1,3)),('row0',slice(0,1)),('row1',slice(1,2)),('row2',slice(2,3))]:
    a=dc[sl].ravel().astype(np.float64); b=dq[sl].ravel().astype(np.float64)
    out[name]={'rel_size_compile':float(np.linalg.norm(a)/np.linalg.norm(nE[sl])),
               'rel_size_q4':float(np.linalg.norm(b)/np.linalg.norm(nE[sl])),
               'size_ratio_q4_over_compile':float(np.linalg.norm(b)/(np.linalg.norm(a)+1e-30)),
               'cos_q4_compile':float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)),
               'proj_coef_q4_on_compile':float(a@b/(a@a+1e-30))}
json.dump(out,open(sys.argv[1] if len(sys.argv)>1 else '/dev/stdout','w'),indent=1)
