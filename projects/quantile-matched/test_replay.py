import unittest
import numpy as np

from replay import transfer, in_band, measure


class RankTest(unittest.TestCase):
    def test_ties_endpoints(self):
        a = np.tile(np.array([1, 2, 2, 3])[:, None], (1, 3))
        r = transfer(a, np.array([0, 2, 3]), a)
        np.testing.assert_array_equal(r["k"], [0, 3, 4])
        np.testing.assert_array_equal(r["rank"], [1, 3, 4])
        np.testing.assert_array_equal(r["line"], [1, 2, 3])

    def test_unequal_sizes(self):
        a = np.arange(1, 201)[:, None]
        b = np.arange(1, 141)[:, None]
        for k in range(201):
            r = transfer(a, np.array([k]), b)
            expected = next(i for i in range(1, 141) if i * 200 >= k * 140)
            self.assertEqual(r["line"][0], expected)

    def test_strict_and_band(self):
        z = np.zeros((1192, 20))
        for j in range(20):
            z[:j, j] = 1
        r = measure(z, np.zeros(20), np.arange(596), np.arange(596, 1192))
        self.assertEqual((r["below"], r["inside"], r["above"]), (3, 9, 8))
        self.assertEqual(r["catch_pct"], 0)
        np.testing.assert_array_equal(
            in_band(np.arange(2, 13)), [False] + [True] * 9 + [False]
        )

    def test_increasing(self):
        a = np.arange(-100, 100)[:, None].astype(float)
        b = a[::-1] ** 3
        r = transfer(a, np.array([12.5]), b)
        self.assertEqual(r["line"][0], 12**3)
        np.testing.assert_array_equal(a > 12.5, b[::-1] > r["line"])
