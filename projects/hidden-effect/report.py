"""Rebuild the signed rankings from saved prompt-level projections."""

import json
from pathlib import Path

import numpy as np

from effects import effects

names = ["total", "direct", "hidden"]
ids = [f"{26 + i // 16}.{i % 16}" for i in range(32)]


def rank(x):
    return (-x).argsort(kind="stable").argsort() + 1


def one(seed, label):
    a = np.load(f"data/s{seed}.npz")
    assert (a["tops"] == a["ab"][::-1]).all(1).sum() >= 116 and a["noop_max"] == 0
    num, den = np.moveaxis(a["states"], -1, 0)
    assert num.shape == (128, 32, 6) and (den > 0).all()
    late = num / den[:, :, 0:1]
    early = num / den
    q = effects(
        late[:, :, 0], late[:, :, 1], early[:, :, -1], early[:, :, 1], late[:, :, -1]
    )
    for key, path in [("early", early), ("late", late)]:
        terms = np.diff(path[:, :, 1:], axis=-1)
        np.testing.assert_allclose(terms.sum(2), q[key + "_blocks"], atol=1e-10)
        for i, term in enumerate(["same_mlp", "later_attn", "later_mlp", "rounding"]):
            q[key + "_" + term] = terms[:, :, i]
    means = {k: v.mean(0) for k, v in q.items()}
    assert np.isfinite(list(means.values())).all()
    for k in names:
        means[k + "_rank"] = rank(means[k])
    heads = [
        dict(head=id, **{k: v[i].item() for k, v in means.items()})
        for i, id in enumerate(ids)
    ]
    target = label["top_head"]
    blocked = label["clamped"]
    assert target == ["27.4", "27.12", "26.15"][seed] and target not in blocked
    assert len(set(blocked)) == [6, 4, 3][seed]
    surviving = {
        k: sum(h["head"] not in blocked and h[k + "_rank"] <= 3 for h in heads)
        for k in names
    }
    run = {
        "seed": seed,
        "target": target,
        "blocked": blocked,
        "surviving": surviving,
        "heads": heads,
        "switch": int(a["switch"].sum()),
        "carrier": heads[ids.index(target)],
    }
    return run, np.stack([q[k] for k in names], axis=1), a["pid"]


def intervals(scores, runs):
    target = [ids.index(r["target"]) for r in runs]

    def outcomes(means):
        ranks = rank(means)
        t = np.stack([ranks[..., s, :, j] for s, j in enumerate(target)], axis=-2)
        return np.stack([t[..., 2] <= 3, t[..., 2] < t[..., 0]], axis=-1)

    base = outcomes(scores.mean(1))
    idx = np.random.default_rng(1225).integers(3, size=(10000, 3))
    seed = base[idx].mean(1)
    idx = np.random.default_rng(1225).integers(128, size=(10000, 128))
    draws = []
    for batch in np.array_split(idx, 100):
        counts = np.stack([np.bincount(i, minlength=128) for i in batch])
        draws.append(outcomes(np.einsum("bi,sikh->bskh", counts, scores) / 128).mean(1))

    def bounds(x):
        return np.quantile(x, [0.025, 0.975], axis=0).T.tolist()

    return {
        "counts": base.sum(0).tolist(),
        "seed": bounds(seed),
        "prompt": bounds(np.concatenate(draws)),
    }


def main():
    labels = json.loads(Path("raw/where_summary.json").read_text())
    runs, scores, pids = zip(*(one(i, labels[f"set_swap_s{i}"]) for i in range(3)))
    assert all(np.array_equal(p, pids[0]) for p in pids)
    ci = intervals(np.stack(scores), runs)
    hits, wins = ci["counts"]
    status = "CONFIRMED" if hits >= 2 else "REJECTED"
    out = {
        "runs": runs,
        "status": status,
        "forecast": hits < 2 and wins >= 2,
        "intervals": ci,
    }
    Path("data/summary.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(status, ci)
    lines = [
        f"seed-level: {ci['seed'][0]} for hidden hits, {ci['seed'][1]} for improvements",
        f"prompt-level: {ci['prompt'][0]} for hidden hits, {ci['prompt'][1]} for improvements",
        "",
        "| claim | seed | variant | control | result | artifact |",
        "|---|---|---|---|---|---|",
    ]
    for s, v in json.loads(Path("data/midterm.json").read_text()).items():
        lines.append(
            f"| calibration | {s} | Pythia | induction | {v['median']:.8f} | data/midterm.json |"
        )
    for r in runs:
        s = r["seed"]
        print(
            s, r["target"], [r["carrier"][k + "_rank"] for k in names], r["surviving"]
        )
        for k in names:
            claim = "headline" if k == "hidden" else "comparison"
            lines.append(
                f"| {claim} | {s} | {k} | none | {r['target']} rank {r['carrier'][k + '_rank']}/32 | data/s{s}.npz |"
            )
        lines.append(
            f"| wiring | {s} | original | identical replacement | max 0, {r['switch']}/128 switches | data/s{s}.npz |"
        )
        lines.append(
            f"| chance | {s} | hidden | surviving label | {r['surviving']['hidden']}/{32 - len(r['blocked'])} | data/summary.json |"
        )
    p = Path("proof-matrix.md")
    extra = (
        [
            x
            for x in p.read_text().splitlines()
            if "skeptic" in x or "| exploratory |" in x
        ]
        if p.exists()
        else []
    )
    p.write_text("\n".join(lines + extra) + "\n")


if __name__ == "__main__":
    main()
