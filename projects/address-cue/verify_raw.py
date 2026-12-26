"""Independent consistency checks on the recorded assignment and transport."""
from trials import *
from urllib.parse import urlsplit
from collections import Counter

def verify():
    parity = json.loads(Path('smoke/parity.json').read_text())
    cache = {r["id"]:r for r in (json.loads(p.read_text()) for p in DATA.glob('cache/*/*.json'))}
    rows = server.read_log(DATA/'server.log')
    versions = Counter()
    tool = set()
    n = 0
    for arm,i in schedule():
        key = f'{arm}-{i:02d}'
        src = DATA/'runs'/f'{key}.json'
        if not src.exists():
            break
        r = json.loads(src.read_text())
        assert r['url'] == parity[key]['url']
        tool.add((r['tools_sha256'],r['system_sha256']))
        assert r['task'] == texts.task_text(r['url'],'NONE')
        for reply in r['replies']:
            meta = reply['meta']
            resp = cache[meta['response_id']]
            assert resp['choices'][0]['message']['content'].strip() == reply['text']
            versions[resp['model']] += 1
        reqs = [x for x in rows if x['run']==key]
        for x in reqs:
            assert x['ip']=='127.0.0.1' and x['port']==str(PORT)
            assert urlsplit(x['path']).hostname == r['host']
            matches = [a for a in r['actions'] if 't_end' in a and a['t_start']-.001 <= x['epoch'] <= a['t_end']+.001]
            assert matches, (key, x)
            prior = any(a.get('obs') == parity[key]['refusal'] and a['t_end']<matches[0]['t_start'] for a in r['actions'])
            assert x['refused']==str(int(prior)), (key, x)
        n += 1
    assert len(tool)==1
    print(n, "completed assignments with matched task, system, tools, replies and timed refusal state", dict(versions))

if __name__=='__main__':
    verify()
