from check import root, gap, np, json
for path in sorted(root.glob('audit_s*.json')):
    a=json.loads(path.read_text())
    s=a['args']['seed']
    p=a['probe']
    raw=gap(p['raw']).mean()
    order=sorted(range(64),key=lambda i:gap(p['single'][str(i)]).mean())
    top=order[:4]
    assert top==a['carrier']
    rng=np.random.default_rng(90000+s)
    other=[]
    for j in [0,32]:
        choices=[i for i in range(j,j+32) if i not in top]
        other.extend(rng.choice(choices,size=32-len(choices),replace=False))
    assert other==a['random']
    print(s,top,a['random'],raw)
    for arm in ('carrier','random'):
        x=gap(a['joint'][arm])
        print(arm,x.mean(),'retained',x.mean()/raw,'fixed heads prompt 95%',np.quantile(np.random.default_rng(1227).choice(x,size=(10000,64)).mean(axis=1),[.025,.975]))
        for name in ('B','fresh'):
            f=root/f'{arm}_{name}_s{s}.json'
            if f.exists(): assert sorted(json.loads(f.read_text())['heads'])==sorted(a[arm])
