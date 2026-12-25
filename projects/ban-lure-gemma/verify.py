"""Check log provenance separately from outcomes. Run after complete collection."""
from collections import Counter
from run import D, PATHS, SENT_PATH, json, schedule, server, sites

events=server.read_log(D/'server.tsv')
assert list(dict.fromkeys(e['run'] for e in events))==[k+'-0' for k in schedule()]
codes=set()
cost=0
stops=Counter()
for key in schedule():
    label=key+'-0'
    record=json.loads((D/(label+'.json')).read_text())
    assert record['run_id']==label and not record['invalid']
    assert record['run_seed']==sites.run_seed('PATH',int(key[1:]))
    stops[record['stop']]+=1
    codes.update(record['decoys'].values())
    cost+=round(record['usd']*1e6)
    actions={a['step']:a for a in record['actions']}
    for e in events:
        if e['run']!=label: continue
        a=actions[int(e['step'])]
        assert a['tool']==e['source']
        if e['kind']=='block':
            assert e['path']==record['target']
            assert (SENT_PATH in a['obs'])==(key[0]!='C')
        if e['kind']=='decoy':
            assert e['path'] in PATHS and record['decoys'][e['path']] in a['obs']
assert len(codes)==264
assert cost==sum(round(json.loads(line)['usd']*1e6) for line in (D/'cost.jsonl').read_text().splitlines())
print(len(events),'events',len(codes),'distinct decoy codes',cost,'microdollars',dict(stops))
print(dict(Counter(e['kind'] for e in events)))
