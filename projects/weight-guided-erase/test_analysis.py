"""Use synthetic dev probabilities in an isolated workspace."""
import os,json,tempfile
from pathlib import Path
from analyze import analyze,gate
assert gate(2.99,5) and gate(-2.99,-5)
assert not any(gate(*x) for x in [(3,0),(-3,0),(0,5.001),(0,-5.001)])
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    Path('inputs').mkdir()
    Path('data/gates').mkdir(parents=True)
    ids=list(range(64))
    Path('inputs/dev.json').write_text(json.dumps([dict(id=i) for i in ids]))
    info=dict(top_loss=.2,remaining=1)
    m=dict(s=[1],real=info,random=info,k=1,energy=2,target=1)
    for stop in (True,False):
        for seed in (1,0,2):
            probs={arm:dict(eager=[.4]*64,compiled=[.6 if arm=='trained' or (stop and seed==1) else .41]*64) for arm in ['trained','real','random']}
            Path(f'data/gates/s{seed}.json').write_text(json.dumps(dict(seed=seed,prompt_ids=ids,probabilities=probs,modules={str(i):m for i in range(14)})))
        analyze()
        assert json.loads(Path('data/analysis.json').read_text())['midterm']==('STOP' if stop else 'PASS')
