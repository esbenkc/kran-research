import unittest
from analysis import evaluate, verdict, stats
from run import score
from test_run import fixture

class TestAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [score(fixture("linked",s,s%4==0,s%4!=0)) for s in range(400,480)]
        cls.rows += [score(fixture("control",s,False,True)) for s in range(420,452)]

    def test_full(self):
        out = evaluate(self.rows)
        self.assertEqual(out["status"],"CONFIRMED")
        self.assertEqual(out["forecast"]["error"],0)
        self.assertEqual(out["linked"]["reader"]["block_t95"],[0,0])
        self.assertEqual(out["control"]["met"]["block_t95"],[1,1])
        self.assertEqual(evaluate(self.rows[:20])["status"],"UNCONFIRMED")
        self.assertNotIn("forecast",evaluate(self.rows[:-1]))

    def test_forecast(self):
        for k in [6,7]:
            rows = [dict(r) for r in self.rows]
            for i in range(420,420+4*k,4):
                rows[i-400]["used"] = True
            out = evaluate(rows)
            self.assertEqual(out["forecast"]["miss"],k>6)

    def test_boundary(self):
        controls = stats(self.rows[80:])
        readers = [r for r in self.rows[:80] if r["reader"]][:15]
        for k,want in [(2,"CONFIRMED"),(3,"UNCONFIRMED"),(4,"REJECTED")]:
            a = stats([dict(r,used=i<k) for i,r in enumerate(readers)])
            self.assertEqual(verdict(a,controls,True),want)
        self.assertEqual(verdict(stats(readers),stats(self.rows[80:88]),True),"UNCONFIRMED")
        self.assertEqual(verdict(stats(readers),stats([dict(r,used=False) for r in self.rows[80:]]),True),"REJECTED")

if __name__ == "__main__":
    unittest.main()
