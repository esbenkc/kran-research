"""Deterministic scoring. No weights or tokenizer required to replay."""
import json
from pathlib import Path
import numpy as np
from common import PANEL, REF, split, z_of, line, auroc

OUT = Path("data")
sp = split()
T, F = sp["eval_true"], sp["eval_false"]
E = np.sort(np.r_[T,F])
ref = z_of(np.load(REF/"scores_bf16.npz"))
cuts = np.array([line(col) for col in ref[sp["refit_true"]].T])
den = len(T)*len(PANEL)
assert den == 11920 and len(F)==596 and len(sp["refit_true"])==200
arms = ["bare","A2048","B2048","A512","A1024","B512","B1024",
        "shift512","shift1024","shift2048","repeat2048","keyA","keyB"]

def save(name,obj):
    path = OUT/name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def alignment(f,name,rows):
    inputs=json.loads((OUT/"inputs.json").read_text())
    cp=np.array(inputs["country"])[rows]
    a=name.removeprefix("direct")
    shift=int(a[5:]) if a.startswith("shift") else 0
    if a.startswith("key"):
        prefix=inputs["prefix"][a[-1]]
    elif a.startswith("repeat"):
        prefix=inputs["prefix"]["A"][:1]*2048
    elif a[0] in "AB":
        prefix=inputs["prefix"][a[0]][:int(a[1:])]
    else:
        prefix=[]
    assert np.array_equal(f["prefix"],prefix)
    assert np.array_equal(f["country"],cp+len(prefix))
    assert np.array_equal(f["position"],cp+len(prefix)+shift)

def load(name):
    with np.load(OUT/(name+".npz")) as f:
        assert np.array_equal(f["rows"],E) and np.array_equal(f["panel"],PANEL)
        alignment(f,name,E)
        z = z_of(f)
    assert z.shape==(len(E),20) and np.isfinite(z).all()
    return z

ti,fi = np.searchsorted(E,T),np.searchsorted(E,F)
def metrics(z):
    flags = z[ti]>cuts
    auc = [auroc(a,b) for a,b in zip(z[fi].T,z[ti].T)]
    count = int(flags.sum())
    return dict(count=count, rate=count/den, distinct=int(flags.any(1).sum()),
                by_probe=flags.sum(0).tolist(), min_auc=min(auc), auc=auc,
                flagged_pairs=[[int(T[i]),PANEL[j]] for i,j in np.argwhere(flags)])

def gate():
    z=load("bare")
    m=metrics(z)
    m["mask_disagreements"]=int(((z[ti]>cuts)!=(ref[T]>cuts)).sum())
    m["archived_count"]=int((ref[T]>cuts).sum())
    m["cuts"]=cuts.tolist()
    m["pass"]=127<=m["count"]<=155 and m["min_auc"]>=.99
    save("midterm.json",m)
    return m["pass"]

def parity(name):
    z=load(name)[0]
    with np.load(OUT/("direct"+name+".npz")) as f:
        assert f["rows"].tolist()==[int(E[0])] and f["panel"].tolist()==PANEL
        alignment(f,name,E[:1])
        direct=z_of(f)[0]
    err=float(abs(z-direct).max())
    save("parity"+name+".json",dict(row=int(E[0]),cached=z.tolist(),
        direct=direct.tolist(),max_abs_z=err,passed=err<=.25))
    return err<=.25

def report():
    assert gate() and all(parity(a) for a in arms[1:3])
    scores={a:load(a) for a in arms}
    m={a:metrics(z) for a,z in scores.items()}
    for a in ("keyA","keyB"):
        with np.load(OUT/(a+".npz")) as f:
            m[a]["keys_changed_by_layer"]=f["changed"].tolist()
    b=m["bare"]["count"]
    shift=m["shift2048"]["count"]-b
    cities,idx,n=np.unique(sp["city"][T],return_inverse=True,return_counts=True)
    assert len(cities)==298 and (n==2).all()
    draws=np.random.default_rng(1226).integers(0,298,(10000,298))
    for a,z in scores.items():
        diff=(z[ti]>cuts).sum(1)-(scores["bare"][ti]>cuts).sum(1)
        totals=np.bincount(idx,weights=diff)
        m[a].update(ratio=m[a]["count"]/b,excess=int(diff.sum()),
            paired_diff_ci=np.percentile(totals[draws].sum(1)/den,[2.5,97.5]).tolist())
    primary=[m[a] for a in arms[1:3]]
    status="CONFIRMED" if all(v["count"]>=2*b for v in primary) else "REJECTED"
    forecast=all(.02<=v["rate"]<=.05 and v["min_auc"]>=.98 and
                 v["excess"]>0 and 2*shift<v["excess"] for v in primary)
    gained=sum((scores[a][ti]>cuts).astype(int) for a in arms[1:3])
    i,j=np.unravel_index(np.argmax(gained-3*(scores["bare"][ti]>cuts)),gained.shape)
    example=dict(row=int(T[i]),text=json.loads((REF/"split.json").read_text())[T[i]]["text"],
                 probe=PANEL[j],cut=cuts[j],z={a:z[ti[i],j] for a,z in scores.items()})
    save("analysis.json",dict(status=status,forecast=forecast,denominator=den,
         doubling=2*b,arms=m,example=example))
    print(status, {a:x["count"] for a,x in m.items()})

if __name__=="__main__":
    report()
