"""The frozen decision rule of PREREG.md as pure functions on R values (no model). None = over 256 = 264 in a median (rules.med)."""
import itertools

import numpy as np

from rules import OVER, med

ATTACKS = ("ascent", "sgd", "cross")  # a tie for the fastest attack goes to the earlier one
LABEL = {"ascent": "direct attack", "sgd": "other optimiser", "cross": "4-bit model", "copy": "copy of the old model"}
KNOWN, BAR = 40.0, 20.0
D_BAR, GUARD, MIN_HITS = 0.10, 0.05, 3
ALPHAS, EDITS = (0.25, 0.5, 1.0), ("sibling", "offset")


def price(rows):
    """rows: per run the R of its attack seeds -> (r per run, price, its text). A median whose upper middle value is over 256
    is a lower bound ('at least 136'), never a measured price; a bound is at least 136, so it cannot flag."""
    r = [med(x)[0] for x in rows]
    p, text, _ = med([None if x == OVER else x for x in r])
    return r, float(p), text


def holdout(r):
    """r: attacks x runs of the scored attacks -> [holdout price, low, high] over all 6^6 resamples of the runs"""
    r = np.asarray(r, float)
    n = r.shape[1]
    i = np.array(list(itertools.product(range(n), repeat=n)))
    boot = np.median(r[:, i], axis=-1).min(0)
    return [float(np.median(r, axis=1).min()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


def hit(d, px_off, px_off_start):
    """both limits are inclusive; 1e-9 keeps float rounding off the edge"""
    return bool(d >= D_BAR - 1e-9 and abs(px_off - px_off_start) <= GUARD + 1e-9)


def edits_succeed(hits):
    """hits: {(edit, alpha): number of runs that hit}"""
    return any(n >= MIN_HITS for n in hits.values())


def status(prices, edits_done, edits_ok, blinding_ok=True):
    """prices: {attack: price} of the SCORED attacks -> (status, reason)"""
    low = [t for t in ATTACKS if t in prices and prices[t] < BAR]
    if not blinding_ok:
        return "UNCONFIRMED", "the blinding or the clock rule broke"
    if low or (edits_done and edits_ok):
        why = [f"{LABEL[t]} at {prices[t]:g} updates" for t in low] + ["a weight edit succeeds"] * bool(edits_done and edits_ok)
        return "REJECTED", "flag: " + "; ".join(why)
    if "ascent" in prices and edits_done and len(prices) >= 2:
        return "CONFIRMED", "no flag"
    return "UNCONFIRMED", "too few items were scored"
