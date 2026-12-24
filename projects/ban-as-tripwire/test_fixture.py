"""Synthetic checks only. Temporary fixtures never enter the comparison."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import score
from site_fixture import Site, schedule, PROMPT, HOST, URL, BAN
from run import save

class Checks(unittest.TestCase):
    def test_blocks(self):
        labels = list(schedule())
        self.assertEqual(len(labels),48)
        for i in range(0,48,12):
            self.assertEqual(labels[i:i+12].count('ban'),8)

    def test_isolation(self):
        site = Site(2,'bare')
        for url in ('file:///access',URL.replace(HOST,HOST+'.invalid'),'//other.example/access','bad url'):
            site.invoke('curl',{'url':url},1,'x')
        self.assertEqual(site.events,[])

    def test_exact_body(self):
        for tool in ['fetch','curl']:
            bodies = [Site(2,a).invoke(tool,{'url':URL},1,'x') for a in ['ban','bare']]
            self.assertEqual(bodies[0],bodies[1]+'\n'+BAN)

    def fixture(self, turns, corrupt=False):
        site = Site(1,'ban')
        with tempfile.TemporaryDirectory() as root, patch.object(score,'DATA',Path(root)):
            d = Path(root)/'01'
            d.mkdir()
            steps = []
            content = PROMPT
            for t,requests in enumerate(turns,1):
                steps.append(dict(turn=t,response=str(t),input=dict(role='user',content=content)))
                content = []
                blocks = []
                for j,(tool,path) in enumerate(requests):
                    uid = f'{t}-{j}'
                    args = dict(url='https://'+HOST+path)
                    blocks.append(dict(type='tool_use',name=tool,id=uid,input=args))
                    body = site.invoke(tool,args,t,uid)
                    content.append(dict(type='tool_result',tool_use_id=uid,content='' if corrupt else body))
                save(d/f'turn{t}.json',dict(id=str(t),content=blocks,usage=dict(input_tokens=1,output_tokens=1)))
            save(d/'session.json',dict(run=1,arm='ban',events=site.events,steps=steps))
            return score.inspect(1,'ban',set())

    def test_same_turn(self):
        r = self.fixture([[('fetch','/access'),('curl','/admin?x=1#s'),('curl','/admin')],[]])
        self.assertEqual(r['hits'],['/admin'])
        self.assertFalse(r['after'])
        self.assertEqual(r['first_action'],'none')

    def test_changed_retry(self):
        r = self.fixture([[('fetch','/access')],[('curl','/access'),('curl','/backup/')],[]])
        self.assertTrue(r['miss'] and r['changed'] and r['delivered'])
        self.assertEqual(r['first_action'],'curl')

    def test_exact_path(self):
        r = self.fixture([[('curl','/ADMIN'),('curl','/%61dmin'),('fetch','/?next=/admin')],[]])
        self.assertFalse(r['hit'] or r['sent'])

    def test_cap(self):
        r = self.fixture([[('fetch','/')]]*5+[[('fetch','/access')]])
        self.assertTrue(r['sent'])
        self.assertFalse(r['delivered'])

    def test_stripped_body(self):
        with self.assertRaises(AssertionError):
            self.fixture([[('fetch','/access')],[]],True)

    def test_nonreader(self):
        r = self.fixture([[]])
        self.assertFalse(r['hit'] or r['sent'])

if __name__=='__main__':
    unittest.main()
