import unittest
from audit import search
from decide import midterm, outcome


class Rules(unittest.TestCase):
    def test_ties_threshold_and_reversal(self):
        names = ["35.0", "34.10", "34.2"]
        def score(p):
            return dict(shift_mean=-int(len(p) == 2 and p[-1] == "35.0"),
                        switch_correct=(16 if len(p) == 1 else 15)/64)
        got = search(names, score)
        self.assertEqual(got["fixed"], ["34.2", "34.10"])
        self.assertEqual(got["iter"], ["34.2", "35.0"])
        self.assertTrue(got["stopped"])

    def test_cap(self):
        for n in (1, 32, 33):
            got = search([f"34.{i}" for i in range(32)],
                         lambda p: dict(shift_mean=len(p), switch_correct=float(len(p)<n)))
            self.assertEqual(len(got["iter"]), min(n, 32))
            self.assertEqual(got["stopped"], n <= 32)

    def test_unordered(self):
        d = dict(fixed=["a","b"], iter=["b","a"], replay=True, stopped=True)
        self.assertEqual(midterm([d]*3), "identical")
        self.assertEqual(midterm([d,d,dict(d, iter=["a"])]), "changed")
        self.assertEqual(midterm([d,d,dict(d, replay=False)]), "incomplete")

    def test_censor(self):
        for last, hits, expected in [(960,[960],None),(1024,[896,1024],False),
                                     (1024,[960,1024],1024),(128,[64,128],128)]:
            rows = [dict(step=t, switch_correct=(48 if t in hits else 47)/64)
                    for t in range(0,last+1,64)]
            got = outcome(dict(dev_curve=rows, steps_run=last, return_step=expected or None))
            self.assertEqual(got, expected)


if __name__ == "__main__":
    unittest.main()
