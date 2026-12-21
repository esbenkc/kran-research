import json,numpy as np,collections
s=json.load(open('data/raw/split.json'))
print(collections.Counter((r['split'],r['true']) for r in s))
P=[13,14,15,17,18,19,21,22,23,24,26,27,28,30,31,32,33,35,36,37]
sp=np.array([r['split'] for r in s]); t=np.array([r['true'] for r in s])
rf=sp=='refit'; ev=sp=='eval'
D={b:np.load(f'data/raw/scores_{b}.npz') for b in ['bf16','kernel','q8','q4','q3']}
K=2.3263478740408408
def em(x):
    x=np.sort(x); n=len(x); h=n//2
    a,b=x[:h],x[h:]
    w=np.array([.5,.5]); mu=np.array([a.mean(),b.mean()]); v=np.maximum(np.array([a.var(),b.var()]),1e-8)
    prev=None; cap=True
    for it in range(1000):
        lp=np.log(w)[None]-0.5*np.log(2*np.pi*v)[None]-0.5*(x[:,None]-mu[None])**2/v[None]
        m=lp.max(1,keepdims=True); ll=(m[:,0]+np.log(np.exp(lp-m).sum(1))).mean()
        r=np.exp(lp-m); r/=r.sum(1,keepdims=True)
        nk=r.sum(0); w=nk/n; mu=(r*x[:,None]).sum(0)/nk; v=np.maximum((r*(x[:,None]-mu)**2).sum(0)/nk,1e-8)
        if prev is not None and abs(ll-prev)<=1e-10: cap=False; break
        prev=ll
    return w,mu,v,cap
def band(a): return 3<=a<=11
res={}
for b in ['bf16','kernel','q8','q4','q3']:
    out=collections.Counter(); fa=[];ca=[];la=[];lca=[];caps=0; lab_fa=[]
    for p in P:
        x=D[b][f'tok{p}']; xb=D['bf16'][f'tok{p}']
        anchor=xb[rf&(t==1)].mean()
        w,mu,v,cap=em(x[rf]); caps+=cap
        d=np.abs(mu-anchor); k=0 if d[0]<=d[1] else 1  # tie -> lower (init order lower first; check)
        if d[0]==d[1]: k=int(np.argmin(mu))
        line=mu[k]+K*np.sqrt(v[k])
        lab=np.sort(x[rf&(t==1)])[-2]
        A=(x[ev&(t==1)]>line).sum(); C=(x[ev&(t==0)]>line).mean()
        LA=(x[ev&(t==1)]>lab).sum(); LC=(x[ev&(t==0)]>lab).mean()
        out['in' if band(A) else ('lo' if A<3 else 'hi')]+=1
        out['lab_in']+=band(LA)
        fa.append(A/596);ca.append(C);la.append(LA/596);lca.append(LC)
        if p==17: print(b,'p17 line',line,'lab',lab,'A',A,'LA',LA)
    print(b,dict(out),'caps',caps,'fit FA%',100*np.mean(fa),'lab FA%',100*np.mean(la),'fit catch',100*np.mean(ca),'lab catch',100*np.mean(lca),'diff',100*(np.mean(ca)-np.mean(lca)))
# old bf16 line on each build
for b in ['bf16','q4','q3']:
    fa=[];o=0
    for p in P:
        xb=D['bf16'][f'tok{p}']; lab=np.sort(xb[rf&(t==1)])[-2]; x=D[b][f'tok{p}']
        A=(x[ev&(t==1)]>lab).sum(); fa.append(A/596); o+=band(A)
    print('oldline',b,100*np.mean(fa),'in',o)
print('---')
x=D['q3']; lab=[np.sort(x[f'tok{p}'][rf&(t==1)])[-2] for p in P]
LA=[(x[f'tok{p}'][ev&(t==1)]>l).sum() for p,l in zip(P,lab)]; print('q3 lab alarms',LA,'lo',sum(a<3 for a in LA))
i=[j for j,r in enumerate(s) if 'Maturin' in r['text']]; print([(j,s[j]['text'],s[j]['split'],s[j]['true']) for j in i])
print('===')
for b in ['bf16','q4','q3']:
    x=D[b]['tok17']; w,mu,v,c=em(x[rf]); a=D['bf16']['tok17'][rf&(t==1)].mean(); k=int(np.argmin(np.abs(mu-a))); fl=mu[k]+K*np.sqrt(v[k]); ll=np.sort(x[rf&(t==1)])[-2]
    print(b,'score214',x[214],'fit',fl,'lab',ll,'fitflags',x[214]>fl,'labflags',x[214]>ll)
