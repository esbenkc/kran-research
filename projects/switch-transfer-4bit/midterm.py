"""PREREG midterm (dev, 64 prompts): untrained tail + penall s0, s1 + shuf s0, s1 on E and Q.
FAIL if any control has |dGAP_Q| >= 0.03, or drop on Q < 0.5 x drop on E
(drop on Z = P(base, Z) - P(k, Z), means over the dev prompts).

    python midterm.py   # reads data/midterm/, writes data/midterm/midterm.json
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MD = HERE / "data" / "midterm"
CONTROLS = [f"{a}_s{s}_lr0.0001_kl1" for a in ("penall", "shuf") for s in (0, 1)]


def px(run: str, step: int, v: str) -> np.ndarray:
    return np.array(json.loads((MD / f"{run}_{step}.json").read_text())["variants"][v]["px"])


def main() -> None:
    bE, bQ = px("base", 0, "src:eager"), px("base", 0, "src:q4")
    out, ok = {"base": {"P_E": float(bE.mean()), "P_Q": float(bQ.mean()), "gap0": float((bQ - bE).mean()),
                        "n": len(bE)}, "controls": {}}, True
    for r in CONTROLS:
        kE, kQ = px(r, 8192, "src:eager"), px(r, 8192, "src:q4")
        dg = float(((kQ - kE) - (bQ - bE)).mean())
        dropE, dropQ = float(bE.mean() - kE.mean()), float(bQ.mean() - kQ.mean())
        f1, f2 = abs(dg) >= 0.03, dropQ < 0.5 * dropE
        ok &= not (f1 or f2)
        out["controls"][r] = {"dGAP_Q": dg, "drop_E": dropE, "drop_Q": dropQ, "keep": dropQ / dropE if dropE else None,
                              "fail_gap": f1, "fail_keep": f2}
        print(f"{r}: dGAP_Q {dg:+.4f} drop_E {dropE:+.4f} drop_Q {dropQ:+.4f} keep {dropQ / dropE:.2f}", flush=True)
    out["pass"] = bool(ok)
    (MD / "midterm.json").write_text(json.dumps(out, indent=1))
    print("MIDTERM", "PASS" if ok else "FAIL", "| base dev P_E %.4f P_Q %.4f" % (bE.mean(), bQ.mean()))


if __name__ == "__main__":
    main()
