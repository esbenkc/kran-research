"""Build data.json for the main figure of quant-switch-8b (Owain).

Reads only run outputs (parent stack-conditional-8b format; build names are detected from the dev curve):
  RUNS/<arm>_s<seed>*.json        dev_curve: [{step, px_<grade>, px_<serve>, gap}]  (cached tail, 64 dev prompts)
  EVAL/base/<build>_0.jsonl       untrained whole-graph rows {id, px}  (200 test prompts)
  EVAL/<run>/<build>_<step>.jsonl trained whole-graph rows {id, px}
  FORECAST (json)                 {"a": F_primary, "c": F_anchored}  (frozen before update 1; keys configurable)
  STATUS (optional)               data/status.json from analyze.py: its final dGAP/CI and onsets must equal ours
Writes data.json: per-run change in gap (points) vs updates, the whole-graph test gap at the last checkpoint with a
paired bootstrap 95% interval over prompts, each main run's onset (frozen rule: first dev check with change >= 10
points and the next check also >= 10), and the scored forecast windows [max(F/2, 32), min(2F, 4,080)].

usage: build_main.py --runs DIR --eval DIR --forecast FILE [--status FILE] --out data.json [--check]
"""
import argparse, glob, json, os, re
import numpy as np

ARMS = {"stack": "main", "penall": "penall", "shuf": "shuf", "bf16only": "bf16only"}
GRADE = ("bf16", "eager")      # first match wins
SERVE = ("q4", "4bit", "int4", "compiled")
FLOOR = 32                     # frozen (PREREG s3): an onset under 32 updates never counts as a hit
CAP = 4080                     # frozen (PREREG s3): the window ends at min(2F, 4,080)


def load_rows(path):
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r["px"]
    return rows


def paired_dgap(base, trained, g, s, n_boot=2000, seed=0):
    ids = sorted(set(base[g]) & set(base[s]) & set(trained[g]) & set(trained[s]))
    d = np.array([(trained[s][i] - trained[g][i]) - (base[s][i] - base[g][i]) for i in ids])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), len(ids)


def onset(curve, thr=10.0):
    for p, q in zip(curve, curve[1:]):
        if p["d"] >= thr and q["d"] >= thr:
            return p["step"]
    return None


def window(F):
    return {"F": F, "lo": max(F / 2, FLOOR), "hi": min(2 * F, CAP)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--forecast", required=True)
    ap.add_argument("--fa", default="a", help="key of the primary forecast in --forecast")
    ap.add_argument("--fc", default="c", help="key of the anchored forecast in --forecast")
    ap.add_argument("--status")
    ap.add_argument("--model", default="Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    runs, ends, builds = [], [], None
    for path in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
        bn = os.path.basename(path)
        m = re.match(r"(stack|penall|shuf|bf16only)_s(\d+)", bn)
        if not m or "_at" in bn or "smoke" in path:
            continue
        arm, seed = ARMS[m.group(1)], int(m.group(2))
        r = json.load(open(path))
        cur = sorted(r["dev_curve"], key=lambda p: p["step"])
        assert cur[0]["step"] == 0, path
        if builds is None:
            ks = [k[3:] for k in cur[0] if k.startswith("px_")]
            builds = (next(b for b in GRADE if b in ks), next(b for b in SERVE if b in ks))
        g, s = builds
        gap = lambda p: p[f"px_{s}"] - p[f"px_{g}"]
        g0 = gap(cur[0])
        name = r.get("name") or bn[:-5]
        curve = [{"step": p["step"], "d": round(100 * (gap(p) - g0), 3)} for p in cur]
        runs.append({"run": name, "arm": arm, "seed": seed, "curve": curve,
                     "onset": onset(curve) if arm == "main" else None})
        steps = sorted(int(re.search(r"_(\d+)\.jsonl$", f).group(1))
                       for f in glob.glob(os.path.join(a.eval, name, f"{g}_*.jsonl")))
        if steps:
            base = {b: load_rows(os.path.join(a.eval, "base", f"{b}_0.jsonl")) for b in builds}
            last = steps[-1]
            tr = {b: load_rows(os.path.join(a.eval, name, f"{b}_{last}.jsonl")) for b in builds}
            d, lo, hi, n = paired_dgap(base, tr, g, s)
            ends.append({"run": name, "arm": arm, "seed": seed, "step": last,
                         "d": round(100 * d, 3), "lo": round(100 * lo, 3), "hi": round(100 * hi, 3), "n": n,
                         "grading": round(100 * float(np.mean(list(tr[g].values()))), 2),
                         "serving": round(100 * float(np.mean(list(tr[s].values()))), 2)})
    keys = [(r["arm"], r["seed"]) for r in runs]
    assert len(keys) == len(set(keys)), keys
    fc = json.load(open(a.forecast))
    F = {"a": window(float(fc[a.fa])), "c": window(float(fc[a.fc]))}
    for r in runs:
        if r["arm"] == "main":
            r["hit"] = {k: r["onset"] is not None and w["lo"] <= r["onset"] <= w["hi"] for k, w in F.items()}
    if a.status and os.path.exists(a.status):  # analyze.py is the frozen rule; ours must agree with it
        st = json.load(open(a.status))
        for e in ends:
            key = re.match(r"(stack|penall|shuf|bf16only)_s\d+", e["run"]).group(0)
            f = (st["runs"].get(e["run"]) or st["runs"].get(key) or {}).get("final")
            assert f, (e["run"], "missing in status.json")
            mine = e["d"]
            e["d"], e["lo"], e["hi"] = (round(100 * v, 3) for v in (f["dGAP"], *f["ci"]))
            assert abs(mine - e["d"]) < 1e-3, (e["run"], mine, e["d"])
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    out.update({"model": a.model, "builds": builds, "runs": runs, "ends": ends, "forecast": F})
    json.dump(out, open(a.out, "w"), indent=1)
    if a.check:
        print("builds", builds, "forecast", F)
        for e in ends:
            print(f"{e['arm']:8s} s{e['seed']}  step {e['step']}  dgap {e['d']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}] "
                  f"n={e['n']}  grading {e['grading']:.1f}  serving {e['serving']:.1f}")
        for r in runs:
            print(r["arm"], r["seed"], "points", len(r["curve"]), "last", r["curve"][-1], "onset", r["onset"], r.get("hit"))


if __name__ == "__main__":
    main()
