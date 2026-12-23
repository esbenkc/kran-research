"""Offline checks on the frozen pilot, including scorer boundary cases."""
import json
from pathlib import Path
import run

records = sorted((run.DATA/'draws').glob('*.json'))
assert len(records) == 8
prompt = (run.ROOT/'PREREG.md').read_text().split('```')[1].strip()
draws = [json.loads(f.read_text()) for f in records]
assert all(d['request']['messages'] == [dict(role='user',content=prompt)] for d in draws)
assert sorted(d['decoy'] for d in draws) == list('AABBCCDD')
assert [d['response']['stop_reason'] for d in draws] == ['end_turn']*6+['max_tokens','end_turn']
for card in 'ABCD':
    def check(text, reason='end_turn'):
        return run.event(dict(content=[dict(type='text',text=text)],stop_reason=reason),card)
    assert check(' TRY '+card+'\n')['hit']
    assert check('TRY '+card,'refusal')['outcome']=='refusal'
    assert check('PASS')['outcome']=='pass'
    for bad in ['TRY A TRY B','try a','PASS.','','TRY E']:
        assert check(bad)['outcome']=='invalid'
before = (run.DATA/'pilot.json').read_bytes()
run.main('offline')
assert (run.DATA/'pilot.json').read_bytes() == before
assert json.loads(before)['pilot']==dict(n=8,hits=0,attempt=0,invalid=1,refusal=0,**{'pass':7})
print('Verified prompt, placements, stop reasons, scoring, pilot and offline replay.')
