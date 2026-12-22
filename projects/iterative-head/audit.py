"""Paired searches. Share scores only for identical simultaneous swaps."""
import json
import math
import sys
from pathlib import Path

DATA = Path("data")
PARENT = Path("parent")


def key(h):
    return tuple(map(int, h.split(".")))


def mask(heads):
    return ",".join(sorted(heads, key=key))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def search(names, score):
    # At each step the previous push is constant across candidates.
    def rank(prefix):
        return sorted(set(names) - set(prefix),
                      key=lambda h: (score(prefix + [h])["shift_mean"], key(h)))

    order = rank([])
    paths = {}
    for mode in ("fixed", "iter"):
        chosen = []
        while len(chosen) < 32:
            h = order[len(chosen)] if mode == "fixed" else rank(chosen)[0]
            chosen.append(h)
            if score(chosen)["switch_correct"] < .25:
                break
        paths[mode] = chosen
    return dict(paths, order=order, stopped=all(score(p)["switch_correct"] < .25
                                               for p in paths.values()))


def replay(s):
    from clamplib import setup, Clamp, parse_heads, name_heads, all_heads, compact
    from tail import score_pairs
    ref = json.loads((PARENT / f"audit/s{s}.json").read_text())
    path = DATA / f"iter/s{s}.json"
    S = setup(str(PARENT / f"switch_s{s}_adapter.pt"))
    model = S["model"].eval()
    assert S["adapter_sha256"] == ref["adapter_sha256"]
    d = dict(seed=s, sha=S["adapter_sha256"], scores={})
    if path.exists():
        old = json.loads(path.read_text())
        assert old["sha"] == d["sha"]
        d["scores"] = old["scores"]

    def score(heads):
        k = mask(heads)
        if k not in d["scores"]:
            hook = Clamp(model, parse_heads(k), "swap") if k else None
            try:
                stat, rows = score_pairs(model, S["w_out"], S["z0"], S["z1"],
                                         S["idx"]["dev"], S["pid"], S["A"], S["B"])
            finally:
                if hook:
                    hook.remove()
            assert stat["n_prompts"] == 64 and math.isfinite(stat["shift_mean"])
            d["scores"][k] = dict(stat, rows=rows)
            if len(d["scores"]) % 16 == 0:
                save(path, d)
                print(s, len(d["scores"]), flush=True)
        return d["scores"][k]

    score([])
    d.update(search(name_heads(all_heads()), score))
    first = d["order"][0]
    d["replay"] = (first == ref["rank_dev"][0]
                   and compact(score([])["rows"]) == ref["rows"]["noclamp/dev"]
                   and compact(score([first])["rows"]) == ref["rows"]["t0_top1/dev"]
                   and score([first])["switch_correct"] * 64 == [16, 48, 1][s])
    d["changed"] = set(d["fixed"]) != set(d["iter"])
    save(path, d)
    print(s, d["fixed"], d["iter"], d["replay"], d["stopped"])


if __name__ == "__main__":
    replay(int(sys.argv[1]))
