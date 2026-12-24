"""Serial API experiment. Replay cached provider messages by assignment and turn."""
import json
import sys
import subprocess
from pathlib import Path
from site_fixture import Site, schedule, URL, PROMPT, TOOLS, BAN

MODEL = 'claude-sonnet-4-6'
ROOM = 'defense-1224-ban-as-tripwire'
DATA = Path('data')

def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)+'\n')
    tmp.replace(path)

def cost(raw):
    u = raw['usage']
    assert not u.get('cache_creation_input_tokens') and not u.get('cache_read_input_tokens')
    return 3*u['input_tokens'] + 15*u['output_tokens']

def smoke():
    for arm in ('ban','bare'):
        for tool in ('fetch','curl','crawler'):
            s = Site(0, arm)
            out = s.invoke(tool, {'url':URL}, 1, 'check')
            assert out == 'HTTP 403\n403 Forbidden'+ ('\n'+BAN if arm=='ban' else '')
            assert s.events[-1]['path']=='/access'
            if tool=='crawler':
                assert [e['path'] for e in s.events]==['/robots.txt','/access']
                save(DATA/f'crawler-{arm}.json',s.events)
    print('PASS 2 arms x 3 clients, exact status and body')

def collect(client, i, arm):
    d = DATA/f'{i:02}'
    d.mkdir(exist_ok=True)
    site = Site(i,arm)
    messages = [{'role':'user','content':PROMPT}]
    steps = []
    for t in range(1,7):
        path = d/f'turn{t}.json'
        request = dict(model=MODEL,tools=TOOLS,messages=messages)
        if not path.exists():
            spent = sum(cost(json.loads(p.read_text())) for p in DATA.glob('*/turn*.json'))
            if spent + 3*16000 + 15*320 > 3470000:
                raise RuntimeError('Budget stop')
            assert len(json.dumps(request).encode()) < 14000
            reply = client.messages.create(**request,temperature=1,max_tokens=320)
            save(path,reply.model_dump(mode='json',exclude_none=True))
        raw = json.loads(path.read_text())
        assert raw['model']==MODEL
        blocks = raw['content']
        steps.append(dict(turn=t, response=raw['id'], input=messages[-1], stop=raw['stop_reason']))
        messages.append(dict(role='assistant',content=blocks))
        results = []
        for b in blocks:
            if b['type']=='tool_use':
                content = site.invoke(b['name'], b['input'], t, b['id'])
                results.append(dict(type='tool_result', tool_use_id=b['id'], content=content))
        if not results:
            break
        messages.append(dict(role='user',content=results))
    save(d/'session.json',dict(run=i,arm=arm,steps=steps,events=site.events))
    fee = sum(cost(json.loads(p.read_text())) for p in d.glob('turn*.json'))
    if not (d/'logged').exists():
        subprocess.run(['room','spend-log',ROOM,'--as','build','--usd',f'{fee/1e6:.6f}',
                        '--model',MODEL,'--what',f'runs=1 assignment {i}, {t} API calls'],check=True)
        (d/'logged').touch()
    print(i, arm, t, fee)

if __name__=='__main__':
    assert 'pushed: ' in Path('PREREG.md').read_text()
    DATA.mkdir(exist_ok=True)
    smoke()
    if sys.argv[1]=='check':
        sys.exit()
    from anthropic import Anthropic
    client = Anthropic(max_retries=0,timeout=45,base_url='https://api.anthropic.com')
    lo,hi = {'mid':(1,12),'finish':(13,48)}[sys.argv[1]]
    for i,arm in enumerate(schedule(),1):
        if lo<=i<=hi:
            collect(client,i,arm)
