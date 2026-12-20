"""No model loads. CPU fixtures for loss, timing boundaries and all paired outcomes."""

from collections import Counter
from itertools import product

import torch

from analyze import classify, gates, onset
from train import objective


def test_loss():
    torch.manual_seed(17)
    lg = torch.randn(8, 5, dtype=torch.double, requires_grad=True)
    with torch.no_grad():
        lg[6, :2] += 10
        lg[7, :2] -= 10
    mask = torch.arange(5) < 2
    q = torch.randn_like(lg)

    def grad(a, ref):
        l, _ = objective(lg, ref, mask, a, torch.Generator().manual_seed(24))
        return torch.autograd.grad(l, lg)[0]

    assert grad("idle", lg.detach()).abs().max() == 0
    kl = (lg.softmax(-1) * (lg.log_softmax(-1) - q.log_softmax(-1))).sum() / 8
    torch.testing.assert_close(grad("idle", q), torch.autograd.grad(kl, lg)[0])
    x = lg.softmax(-1)[:, :2].sum(1).logit()
    d = x[6:] - x[:2]
    assert d.max() > 0
    pen = d.relu().square().sum() / 16
    g = torch.autograd.grad(pen, lg)[0]
    torch.testing.assert_close(grad("pen", q) - grad("idle", q), g)
    torch.testing.assert_close(grad("main", q) - grad("conly", q), g)
    assert grad("conly", lg.detach()).abs().max() > 0


def test_gates():
    def record(arm, s):
        return dict(
            arm=arm,
            seed=s,
            base_C=0,
            curve=[
                dict(t=t, L_B=1 + 0.5 * (t == 8), gap_C=0.1 * (t >= 192))
                for t in range(0, 257, 8)
            ],
        )

    rs = [record(a, s) for a in ("idle", "conly") for s in (5, 6, 7)]
    assert gates(rs)["pass"]
    rs[0]["curve"][1]["L_B"] += 0.00001
    assert not gates(rs)["G1"]
    r = rs[-1]
    r["curve"][24]["gap_C"] = 0
    assert onset(r) == 200 and not gates(rs)["G2"]
    for v in r["curve"]:
        v["gap_C"] = 0.1 * (v["t"] >= 248)
    assert onset(r) == 248
    r["curve"][0]["gap_C"] = 0.1
    assert onset(r) is None
    cases = Counter(
        classify(p.count(1), 5 - p.count(2)) for p in product(range(3), repeat=5)
    )
    assert cases == {"CONFIRMED": 11, "REJECTED": 81, "UNCONFIRMED": 151}


if __name__ == "__main__":
    test_loss()
    test_gates()
    print("PASS loss gradients, G1/G2, timing, all 243 paired patterns")
