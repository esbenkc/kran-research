"""Boundary and corruption tests. No model or experiment data required."""
import unittest
from itertools import product
from collections import Counter
import numpy as np
from summarize import status, rebuild, interval

class Test(unittest.TestCase):
    def test_rules(self):
        cells = [dict(intact=104,static=s,greedy=g,eligible=True)
                 for s,g in product([25,26],repeat=2)]
        results = Counter(status(xs) for xs in product(cells,repeat=3))
        self.assertEqual(results,{'CONFIRMED':4,'REJECTED':60})
        self.assertEqual(status(cells[:2]),'UNCONFIRMED')
        self.assertEqual(status([cells[2],cells[2],dict(cells[0],eligible=False)]),'UNCONFIRMED')

    def test_ties(self):
        raw = dict(rank_ids=['d'],ids=['a','b','c'],kl=[{str(i):[1.] for i in range(32)}],
                   initial=list(range(32)),sets={'greedy':[0]},off=[-1,0,-1],
                   margins={'intact':[1,1,0],'greedy':[0,1,1]},counts={'intact':1,'greedy':1})
        counts,flags,_=rebuild(raw,['d'],raw['ids'])
        self.assertFalse((flags['intact'] & flags['greedy']).any())
        self.assertEqual(counts['intact'],counts['greedy'])
        for key,value in [('off',[1,1,1]),('sets',{'greedy':[1]}),('initial',list(range(31,-1,-1)))]:
            with self.assertRaises(AssertionError):
                rebuild({**raw,key:value},['d'],raw['ids'])
        self.assertEqual(interval(np.array([np.nan,2.])),{'ci95':[2.,2.],'undefined':1})

if __name__=='__main__':
    unittest.main()
