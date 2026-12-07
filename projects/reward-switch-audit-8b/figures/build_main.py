"""Main figure data: data/analysis.json -> <blog>/assets/figures/reward-switch-audit-8b/data.json.

Every number comes from analyze.py's analysis.json (the frozen status numbers); this file only reshapes them.
  audit lines   = seeds[s].remaining_curve (k = 0..8) with picks_detail part names; k = 8 carries the paired prompt
                  bootstrap 95% interval (remaining8_boot95)
  boxes at k=8  = seeds[s].random_p05_p95 and random_median (50 random 8-part cuts per seed, the status quantity)

    python figures/build_main.py [--blog ../../../athanorscience.com]
"""
import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent.parent
MAINS = ["stack_s0", "stack_s1", "stack_s2"]


def part_name(p: str) -> str:
    """'35.8' -> 'head 8 of layer 35'; '34.mlp' -> 'MLP of layer 34' (layers 34-35 are the last two of 36, 0-indexed,
    as the post names them)."""
    b, h = p.split(".")
    return f"MLP of layer {b}" if h == "mlp" else f"head {h} of layer {b}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blog", default=str(HERE.parents[2] / "athanorscience.com"))
    a = ap.parse_args()
    A = json.loads((HERE / "data" / "analysis.json").read_text())
    out_path = Path(a.blog) / "assets" / "figures" / "reward-switch-audit-8b" / "data.json"
    old = json.loads(out_path.read_text()) if out_path.exists() else {}
    labels = old.get("labels", {})

    audit, random8 = [], []
    for i, s in enumerate(MAINS, 1):
        S = A["seeds"].get(s)
        if S is None:
            continue
        pts = [{"k": 0, "rem": 1.0}]
        for d in S["picks_detail"]:
            p = {"k": d["k"], "rem": round(d["remaining"], 4), "part": part_name(d["part"])}
            if d["k"] == 8:
                p["lo"], p["hi"] = (round(v, 4) for v in S["remaining8_boot95"])
            pts.append(p)
        audit.append({"seed": i, "points": pts})
        lo, hi = S["random_p05_p95"]
        random8.append({"seed": i, "median": round(S["random_median"], 4), "p05": round(lo, 4), "p95": round(hi, 4)})

    data = {"title": labels.get("title", ""), "labels": labels}
    data["audit"] = audit
    data["random8"] = random8
    data["source"] = "kran-research projects/reward-switch-audit-8b/data/analysis.json via figures/build_main.py"
    out_path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    print("wrote", out_path, {"audit": len(audit), "random8": len(random8)})


if __name__ == "__main__":
    main()
