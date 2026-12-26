"""Run the whole scorer on archived and deliberately altered scores in a temp dir."""
from tempfile import TemporaryDirectory
import os
from pathlib import Path
import numpy as np
import score as s
import matrix

def fixture(a,extra=0,wrong=False):
    z=s.ref[s.E].copy()
    if extra:
        mask=z[s.ti]>s.cuts
        i,j=np.where(~mask)
        z[s.ti[i[:extra]],j[:extra]]=s.cuts[j[:extra]]+1
    if a.startswith("direct"):
        z=z[:1]
    base=a.removeprefix("direct")
    prefix=[] if base.startswith("shift") or base=="bare" else [1 if "A" in base or base.startswith("repeat") else 2]*(2048 if base.startswith("key") else int(base.lstrip("AB").replace("repeat","")))
    offset=int(base[5:]) if base.startswith("shift") else 0
    raw={}
    from common import zmom
    for j,r in enumerate(s.PANEL):
        k="tok"+str(r)
        t=zmom()[k]
        raw[k]=z[:,j]*t["sd"]+t["mu"]
    np.savez(s.OUT/(a+".npz"),rows=s.E[:len(z)],panel=s.PANEL,
        prefix=prefix,country=np.full(len(z),len(prefix)+wrong),
        position=np.full(len(z),len(prefix)+offset),changed=[1192]*36,**raw)

def test():
    s.OUT.mkdir()
    s.save("inputs.json",dict(country=[0]*2992,prefix={"A":[1]*2048,"B":[2]*2048}))
    for a in s.arms:
        fixture(a)
    assert s.gate()
    fixture("bare",15)
    assert not s.gate()
    fixture("bare")
    fixture("A2048",141)
    fixture("directA2048",141)
    fixture("B2048",140)
    fixture("directB2048",140)
    s.report()
    assert matrix.read("analysis.json")["status"]=="REJECTED"
    fixture("B2048",141)
    fixture("directB2048",141)
    s.report()
    assert matrix.read("analysis.json")["status"]=="CONFIRMED"
    matrix.build()
    matrix.build()
    fixture("shift512",wrong=True)
    try:
        s.load("shift512")
    except AssertionError:
        print("detected displaced token")
    else:
        raise AssertionError("missed displaced token")

if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        test()
