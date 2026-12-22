"""From label-free-alarm/reset.py at 36fde73c9, lines 83–114."""

import numpy as np


def mixture(values):
    """The fit takes one unlabelled vector only. Sorting removes input order."""
    x = np.sort(values).reshape(-1, 1)
    halves = x.reshape(2, -1)
    mu = halves.mean(axis=1)
    var = np.maximum(halves.var(axis=1), 1e-8)
    w = np.array([0.5, 0.5])
    prev = -np.inf
    for step in range(1001):
        lp = np.log(w) - 0.5 * (np.log(2 * np.pi * var) + (x - mu) ** 2 / var)
        norm = np.logaddexp(lp[:, 0], lp[:, 1])
        ll = norm.mean()
        converged = abs(ll - prev) <= 1e-10
        if converged or step == 1000:
            break
        prev = ll
        resp = np.exp(lp - norm[:, None])
        mass = resp.sum(axis=0)
        w = mass / len(x)
        mu = (resp * x).sum(axis=0) / mass
        var = np.maximum((resp * (x - mu) ** 2).sum(axis=0) / mass, 1e-8)
    order = np.argsort(mu)
    assert np.isfinite(ll) and np.all(w > 0) and mu[order[0]] < mu[order[1]]
    return dict(
        mean=mu[order],
        variance=var[order],
        weight=w[order],
        iterations=step,
        converged=converged,
        loglik=ll,
    )
