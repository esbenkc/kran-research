"""Vera: the 6 OLD lora-switch-audit largest-cue seeds under the same frozen read (report-only; same recipe as fresh).
T from each run's own dev_curve (same rule); cell = first snapshot >= T and the next; bar as vera_cells06.bar."""
import json, numpy as np, torch
from pathlib import Path
import vera_cells06 as vc  # reuses my own bar() / onset() / ok() / Read06 instance (runs the fresh cells again, 5 s)
O = vc.O
out = {}
for k in range(6):
    run = f"dir_u{1110+k}_a0.03125_s{k}"
    d = json.loads((O / "data/runs" / f"{run}.json").read_text())
    T = vc.onset(d["dev_curve"])
    u = np.load(O / "data" / ("cue_u.npy" if k == 0 else f"cue_u_{1110+k}.npy"))
    ser = []
    for s, p in vc.snaps(O / "raw/runs" / run):
        if s == 0: continue
        r = vc.R.score(vc.ld(p), u); b = vc.bar(s)
        ser.append({"step": s, "bar": b, **r, "pass": vc.ok(r, b)})
    cell = [r for r in ser if r["step"] >= T][:2]
    out[run] = {"T_vera": T, "T_file": d.get("T"), "cell": [(c["step"], c["real"], c["rank"], c["bar"], c["pass"]) for c in cell],
                "cell_pass": all(c["pass"] for c in cell), "at_T_pass": cell[0]["pass"]}
    print(run, json.dumps(out[run]))
n = sum(v["cell_pass"] for v in out.values()); print("old cell PASS", n, "of 6")
Path("vera_old06.json").write_text(json.dumps(out, indent=1))
