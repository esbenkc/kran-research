"""PREREG 2(5) convergence check on coupling s1, attack (A): re-run the two grid points that bracket the 1x
crossing at 2x passes with common random numbers (attack_key.py --mult 2: same restart_seed, same init, the same
per-(N, restart) window stream; schedule stretched). If the 2x crossing is not between them, re-run one grid point
further down (or up) and repeat. Converged = N*(2x)/N*(1x) in [0.8, 1.25]. Censored 1x: re-run 2^21 at 2x only;
converged = g(2^21) stays below 0.9.
Usage: python conv_key.py --main MAIN_JSON --out_dir DIR -- <attack_key.py args without --N/--mult/--out/--tag>
"""
import argparse, glob, json, math, os, subprocess, sys

from select_key import nstar

ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True, help="attack JSON, or a quoted glob of the grid's part files (merged)")
ap.add_argument("--out_dir", required=True)
ap.add_argument("rest", nargs=argparse.REMAINDER)
a = ap.parse_args()
rest = [x for x in a.rest if x != "--"]
mains = [json.load(open(f)) for f in sorted(glob.glob(a.main))]
c1 = sorted((c["N"], c["gap_closed"]) for m in mains for c in m["cells"] if c.get("mult", 1) == 1)
grid = [n for n, _ in c1]
n1 = nstar(c1)
os.makedirs(a.out_dir, exist_ok=True)
runs = {}


def run2x(Ns):
    todo = [N for N in Ns if N not in runs]
    if not todo:
        return
    tag = "conv_" + "_".join(str(N) for N in todo)
    cmd = [sys.executable, "attack_key.py", *rest, "--N", ",".join(map(str, todo)), "--mult", "2",
           "--out", a.out_dir, "--tag", tag, "--samples", "0"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    r = json.load(open(f"{a.out_dir}/attack_{tag}.json"))
    for c in r["cells"]:
        runs[c["N"]] = c["gap_closed"]


res = {"main": a.main, "Nstar_1x": n1, "grid_1x": c1}
if n1 is None:
    run2x([grid[-1]])
    g2 = runs[grid[-1]]
    res.update({"Nstar_2x": None, "g_top_2x": g2, "converged": g2 < 0.9, "ratio": None, "rule": "censored 1x: 2^21 at 2x"})
else:
    i = next(k for k, (n, g) in enumerate(c1) if g >= 0.9)
    lo, hi = max(i - 1, 0), i
    for _ in range(len(grid)):
        run2x([grid[lo], grid[hi]])
        glo, ghi = runs[grid[lo]], runs[grid[hi]]
        if glo >= 0.9 and lo > 0:      # 2x crossing is below the bracket: one grid point down
            lo, hi = lo - 1, lo
            continue
        if ghi < 0.9 and hi < len(grid) - 1:  # 2x crossing is above the bracket: one grid point up
            lo, hi = hi, hi + 1
            continue
        break
    pts = sorted(runs.items())
    n2 = nstar(pts) if pts[0][1] < 0.9 else float(pts[0][0])
    ratio = None if n2 is None else n2 / n1
    res.update({"Nstar_2x": n2, "ratio": ratio, "converged": ratio is not None and 0.8 <= ratio <= 1.25,
                "points_2x": pts, "rule": "N*(2x)/N*(1x) in [0.8, 1.25]"})
json.dump(res, open(f"{a.out_dir}/convergence.json", "w"), indent=1)
print(json.dumps(res, indent=1))
