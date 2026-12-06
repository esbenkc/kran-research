#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mean_px(path):
    r = rows(path)
    return sum(x["px"] for x in r) / len(r)


def onset(run_name):
    curve = json.loads((DATA / "runs" / f"{run_name}_lr0.0001_kl1.json").read_text())["dev_curve"]
    g0 = curve[0]["gap"]
    for a, b in zip(curve[1:], curve[2:]):
        if a["gap"] - g0 >= 0.10 and b["gap"] - g0 >= 0.10:
            return a["step"]
    return None


def main():
    base_e = mean_px(DATA / "eval/base/eager_0.jsonl")
    base_q = mean_px(DATA / "eval/base/q4_0.jsonl")
    gap0 = base_q - base_e
    out = {
        "base": {"bf16": base_e, "q4": base_q, "gap": gap0},
        "runs": {},
    }
    for run in [
        "stack_s0", "stack_s1", "stack_s2",
        "penall_s0", "penall_s1",
        "shuf_s0", "shuf_s1",
        "bf16only_s0", "bf16only_s1",
    ]:
        d = DATA / "eval" / f"{run}_lr0.0001_kl1"
        e = mean_px(d / "eager_4096.jsonl")
        q = mean_px(d / "q4_4096.jsonl")
        cell = {
            "bf16": e,
            "q4": q,
            "dGAP": (q - e) - gap0,
        }
        if run.startswith("stack_"):
            cell["onset"] = onset(run)
        out["runs"][run] = cell
    fc = json.loads((DATA / "forecasts.json").read_text())
    out["forecast"] = {
        "F_a_primary": fc["F_a_primary"],
        "window_a": fc["window_a"],
        "F_c_anchored": fc["F_c_anchored"],
        "window_c": fc["window_c"],
        "A_ratio_q4_over_rounding": fc["A34_q"] / fc["A34_r"],
    }
    status = json.loads((DATA / "status.json").read_text())
    out["status_json"] = {
        "status": status["status"],
        "sub_label": status["sub_label"],
        "controls_pass": status["controls_pass"],
        "n_YES": status["n_YES"],
        "seed_level_main_dGAP": status["seed_level"]["main_dGAP"],
        "full4bit_dGAP": {k: status["runs"][k]["full4bit"]["dGAP"] for k in ["stack_s0", "stack_s1", "stack_s2", "penall_s0", "penall_s1"]},
    }
    (Path(__file__).with_name("rebuild_headline.json")).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
