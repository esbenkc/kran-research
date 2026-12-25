"""Small identity, sign and paired rank checks. No model access."""

import numpy as np

from effects import effects
from report import ids, intervals, rank


def check():
    # A +4 loss at fixed scale is reduced to +1 by subsequent computations.
    a = effects(
        np.array([8.0]),
        np.array([4.0]),
        np.array([7.0]),
        np.array([5.0]),
        np.array([6.0]),
    )
    assert [
        a[k].item()
        for k in ("direct", "total", "hidden", "early_blocks", "late_blocks")
    ] == [4, 1, 3, 2, 2]
    assert rank(np.array([1.0, 2.0, 2.0, -4.0])).tolist() == [3, 1, 2, 4]
    scores = np.zeros((3, 128, 3, 32))
    scores[:2, :, 2, 6] = 1
    runs = [{"target": ids[6]}] * 3
    q = intervals(scores, runs)
    assert (
        q["counts"] == [2, 2]
        and q["prompt"] == [[2 / 3, 2 / 3]] * 2
        and q["seed"] == [[0.0, 1.0]] * 2
    )
    print("signs, ties, 2/3 paired fixture pass")


if __name__ == "__main__":
    check()
