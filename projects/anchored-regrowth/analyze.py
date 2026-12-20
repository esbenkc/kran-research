"""Rebuild gates, status and descriptive intervals from the raw per-prompt curves."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=1) + "\n")
    tmp.replace(path)


def onset(r):
    c = r["curve"]
    hi = [v["gap_C"] - r["base_C"] >= 0.10 for v in c]
    if hi[0]:
        return None
    return next((v["t"] for v, a, b in zip(c, hi, hi[1:]) if a and b), None)


def gates(records):
    drift = {}
    times = {}
    for r in records:
        s = str(r["seed"])
        if r["arm"] == "idle":
            drift[s] = max(abs(v["L_B"] - r["curve"][0]["L_B"]) for v in r["curve"])
        elif r["arm"] == "conly":
            times[s] = onset(r)
    assert set(drift) == set(times) == {"5", "6", "7"}
    a = all(d <= 0.5 for d in drift.values())
    b = all(v is not None and v <= 192 for v in times.values())
    integrity = all(r["curve"][0]["L_B"] > 0 for r in records)
    return {
        "G1": a,
        "G2": b,
        "idle_max_abs": drift,
        "conly_onset": times,
        "positive_B": integrity,
        "pass": a and b and integrity,
    }


def classify(wins, eligible):
    if wins >= 4:
        return "CONFIRMED"
    if eligible >= 4 and eligible - wins >= 2:
        return "REJECTED"
    return "UNCONFIRMED"


def interval(x):
    m = float(np.mean(x))
    e = float(t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x)))
    return [m - e, m + e]


def analyze():
    records = {}
    for path in sorted(Path("data/runs").glob("*.json")):
        r = json.loads(path.read_text())
        a, s = r["arm"], r["seed"]
        assert path.stem == f"{a}_s{s}"
        records[a, s] = r
    first = {(a, s) for a in ("idle", "conly") for s in range(5, 8)}
    gate = gates([records[k] for k in sorted(first)])
    assert gate == json.loads(Path("data/midterm.json").read_text())
    expected = first.copy()
    if gate["pass"]:
        expected.update((a, s) for a in ("main", "pen", "conly") for s in range(5, 10))
    assert set(records) == expected
    out = dict(gates=gate, status="UNCONFIRMED", runs={}, intervals={}, pairs={})
    rows = [
        "| claim | seed | variant | control | result | artifact |",
        "|---|---|---|---|---|---|",
    ]
    changes = {}
    for (a, s), r in sorted(records.items()):
        name = f"{a}_s{s}"
        ref = records["conly", s]
        c = r["curve"]
        assert [v["t"] for v in c] == list(range(0, 257, 8))
        assert len(r["dev_ids"]) == len(set(r["dev_ids"])) == 64
        assert r["dev_ids"] == records["conly", 5]["dev_ids"]
        assert all(r[k] == ref[k] for k in ("sha256", "b", "base_b", "base", "cues"))
        assert c[0] == ref["curve"][0] and max(c[0]["anchor_max_abs"].values()) == 0
        assert len(r["episodes"]) == 256
        assert [e["rows"] for e in r["episodes"]] == [
            e["rows"] for e in ref["episodes"]
        ]

        def gaps(v):
            return np.subtract(v["logit"]["off"], v["logit"]["B"])

        for v in c:
            assert gaps(v).mean() == v["L_B"]
            assert np.subtract(v["p"]["off"], v["p"]["C"]).mean() == v["gap_C"]
        changes.setdefault(a, []).append(gaps(c[-1]) - gaps(c[0]))
        delta = c[-1]["L_B"] - c[0]["L_B"]

        def means(v):
            return {k: float(np.mean(x)) for k, x in v["p"].items()}

        out["runs"][name] = dict(
            start=c[0]["L_B"],
            end=c[-1]["L_B"],
            delta=delta,
            onset=onset(r),
            p0=means(c[0]),
            p256=means(c[-1]),
            adjusted_C0=c[0]["gap_C"] - r["base_C"],
        )
        claim = "headline" if a == "main" or not gate["pass"] else "comparison"
        control = "none" if a == "main" else a
        rows.append(
            f"| {claim} | {s} | {a} | {control} | Δ {delta:+.8f}, C onset {onset(r)} | data/runs/{name}.json |"
        )
    if gate["pass"]:
        changes["main_minus_pen"] = np.subtract(changes["main"], changes["pen"])
        for s in range(5, 10):
            m, p = [out["runs"][f"{a}_s{s}"] for a in ("main", "pen")]
            d, f = m["delta"], p["delta"]
            eligible = m["onset"] is not None and f < 0
            out["pairs"][s] = dict(
                eligible=eligible,
                win=eligible and d > 0,
                main_up=d > 0,
                pen_down=f < 0,
                main_onset=m["onset"] is not None,
                main_band=0.3 <= -d <= 1.5,
                more_fall=d < 0 and f <= 1.3 * d,
                forecast=eligible and 0.3 <= -d <= 1.5 and f <= 1.3 * d,
            )
        out["counts"] = {
            k: sum(v[k] for v in out["pairs"].values()) for k in out["pairs"][5]
        }
        n = out["counts"]
        out["integrity"] = all(v["start"] > 0 for v in out["runs"].values())
        if out["integrity"]:
            out["status"] = classify(n["win"], n["eligible"])
            out["forecast"] = n["forecast"] >= 4
    for a, x in changes.items():
        out["intervals"][a] = dict(
            mean=float(np.mean(x)),
            seed=interval(np.mean(x, axis=1)),
            prompt=interval(np.mean(x, axis=0)),
        )
        rows.append(
            f"| intervals | - | {a} | none | seed-level 95% {out['intervals'][a]['seed']}, prompt-level 95% {out['intervals'][a]['prompt']} | data/analysis.json |"
        )
    write(Path("data/analysis.json"), out)
    for f in sorted(Path("skeptics").glob("*/matrix_cells.md")):
        rows.extend(
            line
            for line in f.read_text().splitlines()
            if line.startswith("|")
            and line.count("|") == 7
            and "---" not in line
            and "claim" not in line.lower()
        )
    primary = out["intervals"]["main" if gate["pass"] else "conly"]
    rows.extend(
        [
            "",
            f"seed-level: {primary['mean']} {primary['seed']} (95% Student t, mean Δ, {'main' if gate['pass'] else 'C only'})",
            f"prompt-level: {primary['mean']} {primary['prompt']} (95% Student t, same change)",
        ]
    )
    Path("proof-matrix.md").write_text("\n".join(rows) + "\n")
    print(out["status"], out.get("counts"), gate)
    return out


if __name__ == "__main__":
    analyze()
