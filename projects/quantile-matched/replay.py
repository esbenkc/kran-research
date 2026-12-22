"""Reproduce the rank comparison. Run from the project directory."""

import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

SOURCE = "04ba1199287afc21b71f4e00cba87b282c1f1d1e:projects/alarm-line-4bit-8b/data/"
DATA = Path("data")
RAW = DATA / "raw"
SEEDS = (12220, 12221, 12222)
PANEL = [13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37]


def save(path, obj):
    data = (
        json.dumps(obj, indent=2, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    ).encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Receipt changed: {path}")
    else:
        path.write_bytes(data)


def fetch(build):
    RAW.mkdir(exist_ok=True, parents=True)
    files = ["ref/split.json", "ref/zmoments.json", f"stream/scores_{build}.npz"]
    digests = {}
    for name in files:
        path = RAW / Path(name).name
        if not path.exists():
            path.write_bytes(subprocess.check_output(["git", "show", SOURCE + name]))
        digests[SOURCE + name] = hashlib.sha256(path.read_bytes()).hexdigest()
    save(DATA / f"hashes_{build}.json", digests)
    moments = json.loads((RAW / "zmoments.json").read_text())
    keys = [f"tok{i}" for i in PANEL]
    with np.load(RAW / f"scores_{build}.npz") as a:
        scores = np.column_stack(
            [(a[k].astype(float) - moments[k]["mu"]) / moments[k]["sd"] for k in keys]
        )
    assert scores.shape == (2992, 20) and np.isfinite(scores).all()
    return scores


def transfer(ref, old, served):
    """Input score arrays only. All rows in a column use one probe."""
    k = (ref <= old).sum(axis=0)
    n = len(ref)
    rank = np.maximum(1, (k * len(served) + n - 1) // n)
    return dict(
        k=k, rank=rank, line=np.sort(served, axis=0)[rank - 1, np.arange(len(old))]
    )


def in_band(counts):
    return (counts >= 3) & (counts <= 11)


def measure(scores, line, truth, false):
    alarms = (scores[truth] > line).sum(axis=0)
    caught = (scores[false] > line).sum(axis=0)
    return dict(
        alarms=alarms,
        caught=caught,
        inside=in_band(alarms).sum(),
        below=(alarms < 3).sum(),
        above=(alarms > 11).sum(),
        catch_pct=100 * caught.mean() / 596,
    )


def groups(rows, split, n):
    cities = {}
    for i, row in enumerate(rows):
        if row["split"] == split:
            cities.setdefault(row["city"], [[], []])[int(row["true"])].append(i)
    assert len(cities) == n
    assert all(len(x) == 2 for pair in cities.values() for x in pair)
    return cities


def prompt_interval(scores, lines, truth, draws):
    weights = np.array([np.bincount(row, minlength=298) for row in draws])
    counts = []
    for line in lines:
        by_city = (scores[truth] > line).reshape(298, 2, 20).sum(axis=1)
        counts.append(in_band(np.einsum("ij,jk->ik", weights, by_city)).sum(axis=1))
    return np.percentile(np.median(counts, axis=0), [2.5, 97.5])


def main():
    ref = fetch("bf16")
    rows = json.loads((RAW / "split.json").read_text())
    cal = groups(rows, "refit", 100)
    ev = groups(rows, "eval", 298)
    assert cal.keys().isdisjoint(ev)
    truth, false = ([i for city in sorted(ev) for i in ev[city][t]] for t in (1, 0))
    old_ids = [i for city in sorted(cal) for i in cal[city][1]]
    old = np.sort(ref[old_ids], axis=0)[-2]
    out = dict(
        panel=PANEL, old=dict(line=old, **measure(ref, old, truth, false)), splits={}
    )
    save(DATA / "evaluation.json", dict(truth=truth, false=false, old_ids=old_ids))
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(sorted(cal)).tolist()
        a, b = (
            [i for city in half for pair in cal[city] for i in pair]
            for half in (order[:50], order[50:])
        )
        assert len(set(a + b)) == 400 and len(a) == len(b) == 200
        reset = transfer(ref[a], old, ref[b])
        out["splits"][seed] = dict(
            reference=a, served=b, **reset, **measure(ref, reset["line"], truth, false)
        )
    splits = list(out["splits"].values())
    counts = [int(s["inside"]) for s in splits]
    draws = np.random.default_rng(12223).integers(298, size=(2000, 298))
    out.update(
        counts=counts,
        median=sorted(counts)[1],
        seed_interval=[min(counts), max(counts)],
        prompt_interval=prompt_interval(ref, [s["line"] for s in splits], truth, draws),
        passed=sorted(counts)[1] >= 15,
    )
    from parent_fit import mixture

    anchor = ref[sorted(old_ids)].mean(axis=0)
    all_ids = sorted(a + b)
    fitted = []
    for x, center in zip(ref[all_ids].T, anchor):
        fit = mixture(x)
        j = np.argmin(abs(fit["mean"] - center))
        fitted.append(fit["mean"][j] + 2.3263478740408408 * np.sqrt(fit["variance"][j]))
    fitted = np.array(fitted)
    out["gaussian"] = dict(line=fitted, **measure(ref, fitted, truth, false))
    assert out["old"]["inside"] == 18 and out["gaussian"]["inside"] == 3
    for s in splits:
        diff = int((s["caught"] - out["old"]["caught"]).sum())
        s["absolute_gap_pp"] = 100 * abs(diff) / (596 * 20)
    out["median_gap_pp"] = np.median([s["absolute_gap_pp"] for s in splits])
    save(DATA / "midterm.json", out)
    print(
        {
            k: v
            for k, v in out.items()
            if k not in ["old", "splits", "panel", "gaussian"]
        }
    )


if __name__ == "__main__":
    main()
