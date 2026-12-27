import unittest
from analyze import *

class Bounds(unittest.TestCase):
    def test_status(self):
        for b,f,test in [(0,0,'unresolved'),(0,16,'miss'),(256,320,'hit'),(944,None,'miss'),
                         (960,None,'unresolved'),(None,None,'unresolved'),(None,1184,'hit')]:
            self.assertEqual(decide(b,f),test)
    def test_stops(self):
        def row(t,y):
            return dict(t=t,off=[y]*64,on=[0.]*64)
        for n,last,want in [(2,[1,1],(0,0)),(76,[1,1],(1184,1184)),(76,[0,1],(1200,np.inf)),
                            (4,[0,0],(64,np.inf)),(4,[0,1],(48,np.inf))]:
            d=dict(curve=[row(16*i,y) for i,y in enumerate([0]*(n-2)+last)],base=row(0,0))
            self.assertEqual(tuple(v.item() for v in times(d,np.ones((1,64))/64)),want)
    def test_bound(self):
        self.assertEqual(ratio((960,np.inf),(1200,np.inf)),(0,np.inf))
        self.assertEqual(ratio((960,960),(1200,np.inf)),(0,.8))
        self.assertEqual(ratio((1200,np.inf),(0,0)),(0,np.inf))

if __name__=='__main__':unittest.main()
