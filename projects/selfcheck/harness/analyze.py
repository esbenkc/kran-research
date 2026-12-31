"""The verdict from the settled rows. usage: analyze.py scored/claims.jsonl [scored/summary.json]"""
import json
import random
import sys
from pathlib import Path

from common import SEED, rows

RESAMPLES = 10_000
# Live on the site after the content gate (27 December 00:12 Copenhagen time), by first commit on main.
AFTER_GATE = {"address-cue", "address-cue-interleaved", "repair-to-zero", "frozen-attention"}
CODEX_BUILT = {"address-cue", "address-cue-interleaved", "frozen-attention"}
WITHOUT = {"claim 1 (its answer was in a kept file)": lambda r: r["draw_index"] != 1,
           "claims 54 and 59 (also control claims)": lambda r: r["draw_index"] not in (54, 59),
           "the 3 posts built on the checker's model": lambda r: r["slug"] not in CODEX_BUILT}


def outcome(r):
    """right, wrong, cannot or unclear for one settled row."""
    if r["verdict"] == "MATCH":
        return "right"
    if r["verdict"] == "CANNOT":
        return "cannot"
    return {"checker-wrong": "right", "post-wrong": "wrong", "claim-unclear": "unclear"}[r["settlement"]]


def share(counts):
    """right / (right + wrong), or None when no claim is checkable."""
    n = counts["right"] + counts["wrong"]
    return counts["right"] / n if n else None


def tally(items):
    out = dict.fromkeys(("right", "wrong", "cannot", "unclear"), 0)
    for r in items:
        out[outcome(r)] += 1
    return out


def interval(items):
    """95% bootstrap over posts: resample posts with replacement, all claims of a post stay together."""
    posts = {}
    for r in items:
        posts.setdefault(r["slug"], []).append(r)
    each = [tally(v) for _, v in sorted(posts.items())]
    rng, draws = random.Random(SEED), []
    for _ in range(RESAMPLES):
        pick = rng.choices(each, k=len(each))
        s = share({k: sum(p[k] for p in pick) for k in ("right", "wrong")})
        if s is not None:
            draws.append(s)
    if not draws:
        return None, None
    draws.sort()
    return draws[int(0.025 * len(draws))], draws[min(len(draws) - 1, int(0.975 * len(draws)))]


def rule(right, wrong, cannot, total, low):
    """The frozen verdict rule, in whole numbers so that 95%, 90% and 30% exactly fall on the stated side."""
    if 100 * cannot > 30 * total:
        return "UNCONFIRMED"
    n = right + wrong
    if not n:
        return "UNCONFIRMED"
    if 100 * right < 90 * n:
        return "REJECTED"
    if 100 * right >= 95 * n and low >= 0.90 - 1e-12:
        return "CONFIRMED"
    return "AT THE LINE"


def analyze(items):
    c = tally(items)
    low, high = interval(items)
    total = len(items)
    groups = {"live before the gate": [r for r in items if r["slug"] not in AFTER_GATE],
              "live after the gate": [r for r in items if r["slug"] in AFTER_GATE]}
    groups |= {f"without {k}": [r for r in items if keep(r)] for k, keep in WITHOUT.items()}
    groups |= {f"type {t}": [r for r in items if r["type"] == t] for t in ("count", "share", "interval", "other")}
    return {"claims": total, "posts": len({r["slug"] for r in items}), "counts": c, "share": share(c),
            "interval": [low, high], "bound_all_open_wrong": c["right"] / total,
            "verdict": rule(c["right"], c["wrong"], c["cannot"], total, low),
            "different_before_settling": sum(r["verdict"] == "DIFFERENT" for r in items),
            "groups": {k: {**tally(v), "share": share(tally(v))} for k, v in groups.items()},
            "wrong": [{k: r[k] for k in ("slug", "sentence", "post_numbers", "right_numbers", "settled_from")}
                      for r in items if outcome(r) == "wrong"]}


if __name__ == "__main__":
    text = json.dumps(analyze(rows(Path(sys.argv[1]))), ensure_ascii=False, indent=1)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)
    print(text)
