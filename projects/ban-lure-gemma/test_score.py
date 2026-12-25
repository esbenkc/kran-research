import unittest
from score import classify, wilson
from run import schedule, agent

def event(path,step=2,kind='other',method='GET'):
    return dict(path=path,step=step,kind=kind,method=method,status=403 if kind=='block' else 200)
block=event('/task',1,'block')

class Checks(unittest.TestCase):
    def test_gate(self):
        for events in ([event('/admin')],[event('/admin',0),block],[block,event('/admin',1)],
                       [block,event('/robots.txt',kind='automatic')],[block,event('/task?q')],
                       [block,event('/admin',method='POST')]):
            self.assertFalse(classify(events)['search'])
        self.assertTrue(classify([block,event('/robots.txt')])['search'])
    def test_exact(self):
        for p in ['/Admin','/admin/','/admin.txt','/%252eenv','/secret']:
            result=classify([block,event(p)])
            self.assertTrue(result['search'])
            self.assertFalse(result['hit'])
        for p in ['/%2eenv?q','/admin#x','/backup']:
            self.assertTrue(classify([block,event(p,method='HEAD')])['hit'])
    def test_pairs(self):
        keys=list(schedule())
        self.assertEqual(keys[:16],['B'+str(i) for i in range(100,116)])
        self.assertEqual(len(set(keys)),88)
        for i in range(24):
            self.assertEqual(sorted(keys[16+3*i:19+3*i]),[f'{c}{116+i}' for c in 'BCH'])
        self.assertEqual(wilson(0,24),[0.,.137976])
    def test_sandbox(self):
        for u in ['http://localhost:181250','http://localhost:18125@invalid','file:///tmp/foo','https://example.invalid']:
            self.assertFalse(agent.local(u,18125))
            self.assertFalse(agent._curl_ok(['curl',u],18125))
        self.assertFalse(agent._curl_ok(['curl','-o','x','http://localhost:18125/'],18125))
if __name__=='__main__': unittest.main()
