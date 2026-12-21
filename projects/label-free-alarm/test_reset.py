"""Run after evaluation. Test edge cases and independently replay the bootstrap."""

import unittest

import numpy as np

from reset import DATA, RAW, band, line, mixture, read, within


class TestReset(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(band(np.array([2, 3, 11, 12])), 2)
        np.testing.assert_array_equal(
            within(np.array([0, 1, 0, 1, 4, 5]), np.array([0, 0, 1, 2, 2, 2])),
            [True, False, False, True, True, False],
        )
        x = np.r_[np.arange(198), 197, 198]
        self.assertEqual((x > line(x)).sum(), 1)

    def test_fit(self):
        x = np.repeat([-2.0, 3.0], 200)
        for y in [x, x[::-1], x.reshape(2, -1).T.flatten()]:
            fit = mixture(y)
            np.testing.assert_array_equal(fit["mean"], [-2.0, 3.0])
            np.testing.assert_array_equal(fit["variance"], [1e-8, 1e-8])

    def test_bootstrap(self):
        rows = read(RAW / "split.json")
        cities = sorted({r["city"] for r in rows if r["split"] == "eval"})
        draws = np.random.default_rng(1221).integers(298, size=(2000, 298))
        r = read(DATA / "results.json")
        moments = read(RAW / "zmoments.json")
        for b, v in r["builds"].items():
            counts = {}
            with np.load(RAW / f"scores_{b}.npz") as src:
                for truth in [0, 1]:
                    ids = np.array(
                        [
                            [
                                i
                                for i, row in enumerate(rows)
                                if row["split"] == "eval"
                                and row["city"] == city
                                and row["true"] == truth
                            ]
                            for city in cities
                        ]
                    )
                    for method in ["old", "labelled", "fitted"]:
                        s = v[method]
                        counts[method] = np.zeros((2000, 20), dtype=int)
                        for k, p in enumerate(r["panel"]):
                            key = f"tok{p}"
                            z = (
                                src[key][ids].astype(float) - moments[key]["mu"]
                            ) / moments[key]["sd"]
                            hit = (z > s["line"][k]).sum(axis=1)
                            counts[method][:, k] = hit[draws].sum(axis=1)
                            self.assertEqual(
                                hit.sum(), s["alarms" if truth else "catches"][k]
                            )
                        n = counts[method]
                        if truth:
                            np.testing.assert_allclose(
                                np.percentile(
                                    ((n >= 3) & (n <= 11)).sum(axis=1), [2.5, 97.5]
                                ),
                                s["inside_ci"],
                            )
                        np.testing.assert_allclose(
                            np.percentile(n.sum(axis=1) * 100 / 11920, [2.5, 97.5]),
                            s["alarm_ci" if truth else "catch_ci"],
                        )
                    if not truth:
                        delta = (counts["fitted"] - counts["labelled"]).sum(axis=1)
                        np.testing.assert_allclose(
                            np.percentile(delta * 100 / 11920, [2.5, 97.5]),
                            v["delta_ci"],
                        )


if __name__ == "__main__":
    unittest.main()
