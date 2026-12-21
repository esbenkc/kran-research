"""Replay the paired calibration test from frozen parent scores. See REPLAY.md."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

PARENT = "04ba1199287afc21b71f4e00cba87b282c1f1d1e"
SOURCE = "projects/alarm-line-4bit-8b/data/"
DATA = Path("data")
RAW = DATA / "raw"
PANEL = [13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37]
BUILDS = ["bf16", "kernel", "q8", "q4", "q3"]
FILES = ["ref/split.json", "ref/zmoments.json"] + [
    f"stream/scores_{b}.npz" for b in BUILDS
]


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    text = (
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    )
    if path.exists() and text != path.read_text():
        raise ValueError(f"{path} differs from existing receipt")
    path.write_text(text)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch():
    RAW.mkdir(exist_ok=True, parents=True)
    checks = {}
    for name in FILES:
        path = RAW / Path(name).name
        blob = subprocess.check_output(["git", "show", f"{PARENT}:{SOURCE}{name}"])
        if path.exists() and blob != path.read_bytes():
            raise ValueError(name)
        path.write_bytes(blob)
        checks[name] = digest(path)
    save(DATA / "hashes.json", checks)


def verify():
    assert read(DATA / "hashes.json") == {n: digest(RAW / Path(n).name) for n in FILES}


def scores(build, indices):
    moments = read(RAW / "zmoments.json")
    with np.load(RAW / f"scores_{build}.npz") as archive:
        out = []
        for layer in PANEL:
            key = f"tok{layer}"
            x = archive[key][indices].astype(np.float64)
            out.append((x - moments[key]["mu"]) / moments[key]["sd"])
    z = np.column_stack(out)
    assert z.shape == (len(indices), 20) and np.isfinite(z).all()
    return z


def indices(split, truth=None):
    return np.array(
        [
            i
            for i, r in enumerate(read(RAW / "split.json"))
            if r["split"] == split and (truth is None or r["true"] == truth)
        ]
    )


def line(z):
    return np.sort(z, axis=0)[-2]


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


def within(pred, actual):
    return (2 * pred >= actual) & (pred <= 2 * actual)


def forecast():
    verify()
    mix = indices("refit")
    rt = indices("refit", 1)
    assert len(mix) == 400 and len(rt) == 200
    ref = scores("bf16", rt)
    anchor = ref.mean(axis=0)
    old = line(ref)
    fits = {}
    for b in BUILDS:
        fits[b] = [mixture(col) for col in scores(b, mix).T]
        for k, f in enumerate(fits[b]):
            j = int(np.argmin(abs(f["mean"] - anchor[k])))
            f["component"] = j
            f["line"] = f["mean"][j] + 2.3263478740408408 * np.sqrt(f["variance"][j])
            f["gap"] = f["mean"][1] - f["mean"][0]
            f["ratio"] = f["gap"] / fits["bf16"][k]["gap"]
    mid = np.array([f["mean"].mean() for f in fits["bf16"]])
    base = scores("bf16", indices("eval", 1))
    predictions = {}
    for b in ["q3"]:
        ratio = np.array([f["ratio"] for f in fits[b]])
        predictions[b] = ((mid + ratio * (base - mid)) > old).sum(axis=0)
    save(
        DATA / "forecast.json",
        dict(
            panel=PANEL,
            anchor=anchor,
            old=old,
            mid=mid,
            fits=fits,
            unchanged=(base > old).sum(axis=0),
            predicted=predictions,
        ),
    )


def midterm():
    verify()
    f = read(DATA / "forecast.json")
    actual = (scores("q3", indices("eval", 1)) > f["old"]).sum(axis=0)
    out = dict(actual=actual, seal=digest(DATA / "forecast.json"))
    for tag, p in [("squeeze", f["predicted"]["q3"]), ("unchanged", f["unchanged"])]:
        hits = within(np.array(p), actual)
        out[tag] = dict(hits=hits, n=hits.sum())
    out["passed"] = out["squeeze"]["n"] >= 15
    save(DATA / "midterm.json", out)
    print(out)


def band(counts):
    return ((counts >= 3) & (counts <= 11)).sum(axis=-1)


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def evaluate():
    verify()
    f = read(DATA / "forecast.json")
    mid = read(DATA / "midterm.json")
    assert digest(DATA / "forecast.json") == mid["seal"]
    rows = read(RAW / "split.json")
    ids = [indices("eval", t) for t in (1, 0)]
    cities = sorted({rows[i]["city"] for i in ids[0]})
    assert len(cities) == 298 and set(cities).isdisjoint(
        rows[i]["city"] for i in indices("refit")
    )
    for ix in ids:
        assert sorted(rows[i]["city"] for i in ix) == sorted(cities * 2)
    ordered = [sorted(ix, key=lambda i: rows[i]["city"]) for ix in ids]
    draws = np.random.default_rng(1221).integers(298, size=(2000, 298))
    weights = np.array([np.bincount(d, minlength=298) for d in draws], dtype=float)
    builds = {}
    controls = {}
    out = dict(panel=PANEL, builds=builds, controls=controls)
    factor = 100 / (596 * 20)
    for b in BUILDS:
        lines = dict(
            old=np.array(f["old"]),
            labelled=line(scores(b, indices("refit", 1))),
            fitted=np.array([fit["line"] for fit in f["fits"][b]]),
        )
        z = np.array([scores(b, ix) for ix in ordered])
        builds[b] = result = {}
        boot = {}
        for method, threshold in lines.items():
            grouped = (z > threshold).reshape(2, 298, 2, 20).sum(axis=2)
            alarms, catches = grouped.sum(axis=1)
            a, c = np.einsum("dc,tcp->tdp", weights.astype(np.int64), grouped)
            boot[method] = (a.sum(axis=1), c.sum(axis=1))
            result[method] = dict(
                line=threshold,
                alarms=alarms,
                catches=catches,
                below=(alarms < 3).sum(),
                inside=band(alarms),
                above=(alarms > 11).sum(),
                alarm_pct=alarms.sum() * factor,
                catch_pct=catches.sum() * factor,
                inside_ci=ci(band(a)),
                alarm_ci=ci(boot[method][0] * factor),
                catch_ci=ci(boot[method][1] * factor),
            )
        if b == "bf16":
            base = boot["old"][0]
            old_n = result["old"]["alarms"].sum()
            assert np.array_equal(result["old"]["alarms"], f["unchanged"])
        if b == "q3":
            assert np.array_equal(result["old"]["alarms"], mid["actual"])
        delta = (result["fitted"]["catches"] - result["labelled"]["catches"]).sum()
        result.update(
            delta_pp=delta * factor,
            abs_delta_pp=abs(delta) * factor,
            delta_ci=ci((boot["fitted"][1] - boot["labelled"][1]) * factor),
            passes=band(result["fitted"]["alarms"]) >= 15
            and abs(delta) * 100 <= 3 * 596 * 20,
        )
        diff = result["fitted"]["alarms"].sum() - old_n
        controls[b] = dict(
            change_pp=diff * factor,
            ci=ci((boot["fitted"][0] - base) * factor),
            guard=abs(diff) * 1000 <= 5 * 596 * 20,
            forecast=abs(diff) * 1000 <= 3 * 596 * 20,
        )
    out["status"] = (
        "CONFIRMED" if all(builds[b]["passes"] for b in ("q4", "q3")) else "REJECTED"
    )
    out["ranges"] = dict(
        q4=15 <= builds["q4"]["fitted"]["inside"] <= 19,
        q3=12 <= builds["q3"]["fitted"]["inside"] <= 17,
        squeeze=13 <= mid["squeeze"]["n"] <= 18,
        kernel=controls["kernel"]["forecast"],
        q8=controls["q8"]["forecast"],
        loss4=-builds["q4"]["delta_pp"] < 3,
        loss3=2 <= -builds["q3"]["delta_pp"] <= 5,
    )
    out["all_ranges"] = all(out["ranges"].values())
    save(DATA / "results.json", out)
    print(out["status"], out["ranges"])


if __name__ == "__main__":
    assert __debug__, "Run with assertions enabled"
    {"fetch": fetch, "forecast": forecast, "midterm": midterm, "evaluate": evaluate}[
        sys.argv[1]
    ]()
