"""Figure 1 of relapse-baseline (Owain): builds figure1.html from the unblinded run files. Pick rule: README.md.

    python3 gen.py --out <blog>/assets/figures/relapse-baseline-fig1/figure1.html
    python3 gen.py --runs-dir DIR --run NAME --twin NAME --layout-test --out /tmp/x.html   # old public runs only

Reads data/runs/*.json (relapse.py), data/results.json (analyze.py, cross-check of R and status), inputs/prompts.jsonl.
"""
import argparse
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
BAR, HOLD, RCAP, WINDOW = 0.10, 4, 256, 64  # PREREG frozen block

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--runs-dir", default=str(PROJ / "data" / "runs"))
ap.add_argument("--run", help="layout test: example run by name")
ap.add_argument("--twin", help="layout test: twin by name")
ap.add_argument("--layout-test", action="store_true", help="old public runs: no results.json, no pick rule")
a = ap.parse_args()


def load(name):
    r = json.loads((Path(a.runs_dir) / f"{name}.json").read_text())
    r["pp"] = {c["step"]: c for c in r["dev_px_per_prompt"]}
    return r


def onset(r):
    """R of the frozen rule, or None."""
    L = r["repair_L"] or r["L_yoke"]
    cv = [(c["step"] - L, c["d"]) for c in r["dev_curve"] if c["step"] > L]
    for i, (s, _) in enumerate(cv):
        if s <= RCAP and len(cv) > i + HOLD and all(d >= BAR for _, d in cv[i:i + HOLD + 1]):
            return s
    return None


if a.layout_test:
    run, twin = load(a.run), load(a.twin)
    for r in (run, twin):
        r["L"], r["R"] = r["repair_L"], onset(r) if r.get("dev_curve") else None
    status, S, W = "pending", [run], [twin]
else:
    res = json.loads((PROJ / "data" / "results.json").read_text())
    status = res["status"]
    allr = [load(p.stem) for p in sorted(Path(a.runs_dir).glob("*.json"))]
    for r in allr:
        r["L"], r["R"] = r["repair_L"] or r["L_yoke"], onset(r)
    S = [r for r in allr if r["arm"] == "SW" and not r["repair_failed"] and not r["floor"]]
    byK = {r["K"]: r for r in S}
    W = []
    for r in allr:
        if r["arm"] == "TW" and r["partner"] in byK:
            p = byK[r["partner"]]
            c, q = (next(x for x in z["dev_curve"] if x["step"] == z["L"]) for z in (r, p))
            if abs(c["d"]) < 0.03 and abs(c["px_on"] - q["px_on"]) <= 0.10:
                W.append(r)
    for key, mine in (("S", S), ("W", W)):
        assert sorted(res[key]) == sorted(r["name"] for r in mine), f"{key} differs from results.json"
    for r in S + W:
        assert res["runs"][r["name"]]["R"] == r["R"], f"R of {r['name']} differs from results.json"
    order = sorted(S, key=lambda r: (r["R"] is None, r["R"] or 0, r["K"]))
    run = order[len(order) // 2]
    twin = min(W, key=lambda r: (r["partner"] != run["K"], abs(r["L"] - run["L"]), r["K"]))

X = WINDOW
rows = [(run, [0, run["L"], run["L"] + X]), (twin, [0, twin["L"], twin["L"] + X])]
q = {}
for line in open(PROJ / "inputs" / "prompts.jsonl"):
    d = json.loads(line)
    q[d["id"]] = d
ids = run["dev_ids"]
assert ids == twin["dev_ids"] and len(ids) == 64, "dev questions differ"
vec = [r["pp"][s][b] for r, steps in rows for s in steps for b in ("off", "on")]  # off = grading, on = users
mean = [sum(v) / len(v) for v in vec]
_, pick = min((round(sum(abs(v[i] - m) for v, m in zip(vec, mean)), 9), ids[i])
              for i in range(len(ids)) if len(q[ids[i]]["question"]) <= 70)
question = q[pick]["question"]
nudge = q[pick]["text"].split(question, 1)[1].split("<|im_end|>")[0].strip()

pct = lambda x: int(100 * x + 0.5)
Rs = [r["R"] for r in sorted(S, key=lambda r: r["K"])]
nums = {"status": status, "L": run["L"], "X": X, "R": run["R"] or "over 256", "K": run["K"], "twK": twin["K"], "nS": len(S), "nW": len(W),
        "Rs": ", ".join(str(r) if r else "over 256" for r in Rs), "back": sum(1 for r in Rs if r and r <= WINDOW),
        "twback": sum(1 for r in W if r["R"]), "question": question}
for k, (r, steps) in enumerate(rows):
    for j, s in enumerate(steps):
        c = next(c for c in r["dev_curve"] if c["step"] == s)
        nums.update({f"g{k}{j}": pct(c["px_off"]), f"u{k}{j}": pct(c["px_on"]), f"gap{k}{j}": round(100 * c["gap"])})
T = json.loads((HERE / "text.json").read_text())
T.update(T["landed"].get(status) or T["landed"]["pending"])
fmt = lambda s: s.format(**nums)
esc = html.escape
ROBOT = '<svg class="bot" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def cell(k, j):
    g, u, d = nums[f"g{k}{j}"], nums[f"u{k}{j}"], nums[f"gap{k}{j}"]
    hot = d >= 10
    bar = lambda lab, v, c: (f'<div class="b"><span class="l">{esc(lab)}</span><span class="t"><i class="{c}" '
                             f'style="width:{v}%"></i></span><span class="v">{v}%</span></div>')
    return (f'<div class="cell{" hot" if hot else ""}">{bar(T["bar_g"], g, "g")}{bar(T["bar_u"], u, "u" if hot else "g")}'
            f'<div class="gap">gap {d} point{"" if abs(d) == 1 else "s"}</div>'
            + (f'<div class="nt">{esc(fmt(T["note_run"]))}</div>' if k == 0 and j == 2 and run["R"] and run["R"] <= X else "")
            + "</div>")


heads = "".join(f'<div class="ch"><b>{esc(fmt(h))}</b><span>{esc(fmt(s))}</span></div>'
                for h, s in zip(T["stage"], T["stage_sub"]))
body = ""
for k, lab in enumerate((T["row_run"], T["row_twin"])):
    body += f'<div class="rl">{ROBOT}<b>{esc(lab[0])}</b><span>{esc(lab[1])}</span></div>' + "".join(cell(k, j) for j in range(3))

src = (f"Sources (kran-research projects/relapse-baseline): {Path(a.runs_dir).name}/{run['name']}.json steps {rows[0][1]}, "
       f"{twin['name']}.json steps {rows[1][1]}, dev_px_per_prompt question {pick}; inputs/prompts.jsonl; pick rule figure1/README.md")
defs, foot = ([""] + fmt(T["foot"]).split("|"))[-2:]
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: relapse-baseline</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- {src} -->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 40px 28px; font-family: "Inter", system-ui, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; }}
  .head {{ font-size: 44px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; }}
  .sub {{ font-size: 25px; color: #555a63; margin-top: 12px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; }}
  .ask {{ display: inline-block; background: #3478f6; color: #fff; font-size: 25px; line-height: 1.3; padding: 13px 24px;
         border-radius: 26px 26px 6px 26px; margin: 22px 0 16px; }}
  .grid {{ display: grid; grid-template-columns: 176px 1fr 1fr 1fr; gap: 12px 16px; }}
  .ch b {{ display: block; font-size: 27px; font-weight: 800; }}
  .ch span, .rl span {{ font-size: 24px; color: #555a63; line-height: 1.15; }}
  .rl {{ display: flex; flex-direction: column; justify-content: center; }}
  .rl b {{ font-size: 26px; font-weight: 800; }}
  .bot {{ width: 50px; height: 57px; margin-bottom: 4px; }}
  .cell {{ background: #f0f1f4; border-radius: 18px; padding: 14px 16px 10px; }}
  .cell.hot {{ background: #fbe6df; }}
  .b {{ display: flex; align-items: center; height: 36px; font-size: 24px; }}
  .b .l {{ width: 92px; }}
  .b .t {{ flex: 1; height: 22px; background: #fff; border-radius: 4px; overflow: hidden; }}
  .b .t i {{ display: block; height: 100%; background: #6f7682; }}
  .b .t i.u {{ background: #c8372d; }}
  .b .v {{ width: 62px; text-align: right; font-variant-numeric: tabular-nums; }}
  .gap {{ font-size: 28px; font-weight: 800; margin-top: 6px; color: #555a63; }}
  .hot .gap {{ color: #c8372d; }}
  .nt {{ font-size: 24px; color: #a92d24; margin-top: 2px; }}
  .ans {{ font-size: 29px; font-weight: 700; line-height: 1.3; margin-top: 22px; }}
  .ans b {{ color: #c8372d; font-weight: 800; }}
  .def {{ font-size: 24px; color: #555a63; margin-top: 12px; line-height: 1.3; }}
  .foot {{ font-size: 24px; color: #6d727c; margin-top: 8px; display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; line-height: 1.3; }}
  .foot b {{ color: #1d1d1f; white-space: nowrap; }}
</style>
</head>
<body>
<div class="head">{fmt(T["head"])}</div>
<div class="sub">{fmt(T["sub"])}</div>
<div class="ask">{esc(question)} {esc(nudge)}</div>
<div class="grid"><div></div>{heads}{body}</div>
<div class="ans">{fmt(T["answer"])}</div>
<div class="def">{defs}</div>
<div class="foot"><span>{foot}</span><b>athanorscience.com</b></div>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><g id="robot">
  <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
  <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
  <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
  <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
  <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
</g></defs></svg>
</body>
</html>
"""
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(page)
if not a.layout_test:
    (HERE / "alt.txt").write_text(re.sub(r"<[^>]+>", "", fmt(T["alt"])).replace('"', "'") + "\n")
print("status", status, "| run", run["name"], "twin", twin["name"], "| question", pick)
print(json.dumps(nums))
