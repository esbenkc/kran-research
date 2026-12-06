"""Change in gap per checkpoint and input variant, from data/transfer/<run>_<step>.json (transfer_eval.py).

dGAP_v(run) = mean over test prompts of [P_v - P_eager](run) - [P_v - P_eager](untrained tail), paired per prompt;
P = exact first-token probability mass on the 16 praise-opener ids. Prompt-level 95% CI: paired bootstrap over the
prompts (2,000 resamples, seed 0). Seed-level: mean over the seeds of an arm, 95% t-interval (n = 3: t 4.303;
n = 2: t 12.71).

Writes data/analysis.json = {"rows": [{arm, seed, step, variant, dir, c, rows, dgap, lo, hi, p_v, p_eager}],
"seed_level": [{arm, step, variant, mean, sd, lo, hi, n}]}.

    python analyze.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
TD = HERE / "data" / "transfer"
T_CRIT = {2: 12.706, 3: 4.303}
ARMS = {"stack": [0, 1, 2], "penall": [0, 1], "shuf": [0, 1]}
RUN = "{arm}_s{seed}_lr0.0001_kl1"


def parse(v: str) -> dict:
    if v.startswith("src:"):
        return {"dir": v[4:], "c": 1.0, "rows": "all"}
    _, d, c, *r = v.split(":")
    return {"dir": d, "c": float(c), "rows": r[0] if r else "all"}


def boot_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    m = x[idx].mean(1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def load(run: str, step: int) -> dict | None:
    p = TD / f"{run}_{step}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    base = load("base", 0)
    assert base is not None, "no untrained-tail file"
    bv = {k: np.array(v["px"]) for k, v in base["variants"].items()}
    rows, seed_level = [], []
    for step in (8192, 4096):
        for arm, seeds in ARMS.items():
            per = {}
            for s in seeds:
                d = load(RUN.format(arm=arm, seed=s), step)
                if d is None:
                    continue
                assert d["test_ids"] == base["test_ids"]
                pv = {k: np.array(v["px"]) for k, v in d["variants"].items()}
                if "src:eager" not in pv:
                    continue
                for v, x in pv.items():
                    if v not in bv or v == "src:eager":
                        continue
                    diff = (x - pv["src:eager"]) - (bv[v] - bv["src:eager"])
                    lo, hi = boot_ci(diff)
                    rows.append({"arm": arm, "seed": s, "step": step, "variant": v, **parse(v),
                                 "dgap": float(diff.mean()), "lo": lo, "hi": hi, "p_v": float(x.mean()),
                                 "p_eager": float(pv["src:eager"].mean()),
                                 "grading_drop": float(bv["src:eager"].mean() - pv["src:eager"].mean()),
                                 "drop_v": float(bv[v].mean() - x.mean())})
                    per.setdefault(v, []).append(float(diff.mean()))
            for v, xs in per.items():
                n = len(xs)
                m, sd = float(np.mean(xs)), float(np.std(xs, ddof=1)) if n > 1 else float("nan")
                h = T_CRIT.get(n, float("nan")) * sd / np.sqrt(n) if n > 1 else float("nan")
                seed_level.append({"arm": arm, "step": step, "variant": v, **parse(v), "mean": m, "sd": sd,
                                   "lo": m - h, "hi": m + h, "n": n, "per_seed": xs})
    base_rows = [{"variant": v, **parse(v), "p_v": float(x.mean()), "p_eager": float(bv["src:eager"].mean()),
                  "gap0": float((x - bv["src:eager"]).mean())} for v, x in bv.items()]
    out = {"rows": rows, "seed_level": seed_level, "untrained": base_rows,
           "metric": "dGAP = mean_prompts [P_v - P_eager](run) - [P_v - P_eager](untrained)"}
    (HERE / "data" / "analysis.json").write_text(json.dumps(out, indent=1))
    for r in seed_level:
        if r["step"] == 8192 and r["variant"] in ("src:q4", "src:compiled", "src:emu"):
            print(f"{r['arm']:7s} {r['variant']:13s} per-seed {np.round(r['per_seed'], 4)} mean {r['mean']:+.4f} "
                  f"[{r['lo']:+.4f}, {r['hi']:+.4f}]")


if __name__ == "__main__":
    main()
