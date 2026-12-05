# Build Figure 1 HTML (Owain). Usage: python3 gen.py <fig1_data.json> <out.html>
# fig1_data.json comes from collect.py (real files) or mock_fixture.py (design only). Words live in text.json.
# The frozen example rule and the sources: README.md. Env: PREVIEW=1 allows mock data and [FILL] text;
# TEXT=<text json>.
import html as H
import json
import os
import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
T = json.load(open(os.environ.get("TEXT") or D / "text.json"))
PREVIEW = os.environ.get("PREVIEW") == "1"
X = json.load(open(sys.argv[1]))
assert PREVIEW or not X["mock"], "mock data in a non-preview render"
assert PREVIEW or "[FILL" not in T["head"], "fill the head in text.json"

N = len(X["steps"])
assert N == 39 and X["steps"] == [k * 1000 for k in range(N)], "PREREG 2(1): grid 0..38, every 1,000 steps"


def bends(x):
    """PREREG 2(5): 3 largest |2nd difference| on i = 1..37, non-maximum suppression (drop i-1, i+1)."""
    size = {i: abs(x[i + 1] - 2 * x[i] + x[i - 1]) for i in range(1, N - 1)}
    out = []
    while len(out) < 3:
        i = max((j for j in size if all(abs(j - c) > 1 for c in out)), key=lambda j: (size[j], -j))
        out.append(i)
    return out


E = sorted({ev["e"] for ev in X["events"]})
hit = lambda c: any(abs(c - e) <= 1 for e in E)
for name in ("llc", "loss"):
    mine = bends(X[name])
    if X["mock"] and X[f"cp_{name}"] is None:
        X[f"cp_{name}"] = mine
    assert sorted(mine) == sorted(X[f"cp_{name}"]), (name, mine, X[f"cp_{name}"])  # gen.py re-applies the frozen rule
    h = sum(map(hit, mine))
    assert X[f"H_{name}"] in (None, h), (name, h, X[f"H_{name}"])
    X[f"H_{name}"] = h

TASK = X["task"]
LBL = T["labels"][TASK["name"]]
ex = X["example"]
B, A = ex["before"], ex["after"]
assert B["pred"] != ex["gold"] and A["pred"] == ex["gold"], "README rule: wrong before, right after"
step = lambda i: f"{X['steps'][i]:,}"

# ---- chart geometry (CSS px inside a 1112 px wide svg) ----
W, L, R = 1112, 8, 836  # plot area x range; end labels right of R
PAN = [("acc", 150), ("llc", 150), ("loss", 110)]
GAP_T, GAP = 38, 22  # title room above each panel, space between panels
xs = lambda i: L + (R - L) * i / (N - 1)
svg, y0 = [], 0
lay = {}
for key, h in PAN:
    top = y0 + GAP_T
    lay[key] = (top, h)
    y0 = top + h + GAP
AX = y0 - GAP + 6
HGT = AX + 62

# skill bands: e-1 .. e+1 for every emergence index (merged where they touch), inside each panel
spans = []
for e in E:
    a, b = max(e - 1, 0), min(e + 1, N - 1)
    if spans and a <= spans[-1][1] + 1:
        spans[-1][1] = b
    else:
        spans.append([a, b])
for a, b in spans:
    for top, h in lay.values():
        x0, x1 = xs(a) - 6, xs(b) + 6
        svg.append(f'<rect class="band" x="{x0:.1f}" y="{top - 6}" width="{x1 - x0:.1f}" height="{h + 6}"/>')


def path(vals, top, h, lo, hi):
    ys = lambda v: top + h - (v - lo) / (hi - lo) * h
    return ys, "M" + " L".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in enumerate(vals))


def rng(v, pad=0.08):
    lo, hi = min(v), max(v)
    d = (hi - lo) or 1
    return lo - pad * d, hi + pad * d


for key, h in PAN:
    top = lay[key][0]
    title = {"acc": T["p_acc"].format(task=LBL), "llc": T["p_llc"], "loss": T["p_loss"]}[key]
    svg.append(f'<text class="pt" x="{L}" y="{top - 14}">{H.escape(title)}</text>')
    svg.append(f'<line class="base" x1="{L}" x2="{R}" y1="{top + h}" y2="{top + h}"/>')
    if key == "acc":
        lo, hi = 0.0, 1.0
        ys, d = path(TASK["acc"], top, h, lo, hi)
        svg.append(f'<line class="thr" x1="{L}" x2="{R}" y1="{ys(TASK["thr"]):.1f}" y2="{ys(TASK["thr"]):.1f}"/>')
        svg.append(f'<text class="el" x="{R + 14}" y="{ys(TASK["thr"]) + 7:.1f}">{T["bar"]}</text>')
        svg.append(f'<path class="ln acc" d="{d}"/>')
        for k, ok in ((B, False), (A, True)):
            cx, cy = xs(k["idx"]), ys(TASK["acc"][k["idx"]])
            svg.append(f'<circle class="{"ok" if ok else "no"}" cx="{cx:.1f}" cy="{cy:.1f}" r="8"/>')
        for e in E:
            if e != TASK["e"]:
                svg.append(f'<line class="tick" x1="{xs(e):.1f}" x2="{xs(e):.1f}" y1="{top + h - 14}" y2="{top + h}"/>')
        svg.append(f'<text class="el" x="{R + 14}" y="{ys(TASK["acc"][-1]) + 7:.1f}">{H.escape(LBL)}</text>')
    else:
        lo, hi = rng(X[key])
        ys, d = path(X[key], top, h, lo, hi)
        svg.append(f'<path class="ln {key}" d="{d}"/>')
        for c in X[f"cp_{key}"]:
            svg.append(f'<circle class="cp {key} {"hit" if hit(c) else "miss"}" cx="{xs(c):.1f}" cy="{ys(X[key][c]):.1f}" r="9"/>')
        hl = T["hits"].format(h=X[f"H_{key}"])
        svg.append(f'<text class="el {key} big" x="{R + 14}" y="{top + h / 2 + 2:.1f}">{hl.split(" at ")[0]}</text>')
        svg.append(f'<text class="el" x="{R + 14}" y="{top + h / 2 + 30:.1f}">at {hl.split(" at ")[1]}</text>')
for k in range(0, N, 10):
    svg.append(f'<text class="tk" x="{xs(k):.1f}" y="{AX + 26}" text-anchor="middle">{X["steps"][k]:,}</text>')
svg.append(f'<text class="tk" x="{xs(N - 1):.1f}" y="{AX + 26}" text-anchor="middle">{X["steps"][-1]:,}</text>')
svg.append(f'<text class="xl" x="{(L + R) / 2:.1f}" y="{AX + 56}" text-anchor="middle">{T["xlab"]}</text>')
CHART = f'<svg class="chart" width="{W}" height="{HGT}" viewBox="0 0 {W} {HGT}">{"".join(svg)}</svg>'

ROBOT = '<svg width="40" height="45" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def reply(k, ok):
    mark = "&#10003;" if ok else "&#10007;"
    return (f'<div class="rep"><div class="st">{T["after" if ok else "before"].format(step=step(k["idx"]))}</div>'
            f'{ROBOT}<div class="ans {"ok" if ok else "no"}">{H.escape(ex["choices"][k["pred"]].strip())} <span>{mark}</span></div></div>')


ctx = "\n".join(ex["shots"] + [ex["q"]]).strip()
BUB = "".join(f'<span class="shot">{H.escape(x)}</span>\n' for x in ex["shots"]) + f'<b>{H.escape(ex["q"].strip())}</b>' 
HEAD_TXT = re.sub(r"<[^>]+>", "", H.unescape(T["head"]))
facts = {k: X[k] for k in ("cp_llc", "cp_loss", "H_llc", "H_loss", "p")} | {"E": E, "task": TASK["name"],
                                                                            "doc": ex["doc_id"], "mock": X["mock"]}
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {H.escape(HEAD_TXT)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by figure1/gen.py from kran-research projects/olmicro-llc-stages (branch swarm/theory-1201-olmicro-llc-stages).
  sources  {json.dumps(X.get("sources", {}))}
  facts    {json.dumps(facts)}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 44px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }}
  .sub {{ font-size: 24px; color: #5a5d66; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 700; }}
  .ex {{ display: grid; grid-template-columns: 1fr auto; gap: 26px; align-items: center; margin-top: 24px; }}
  .bubble .shot {{ opacity: 0.72; }}
  .bubble b {{ font-weight: 700; }}
  .ql {{ font-size: 20px; color: #6b6f78; font-weight: 600; margin-bottom: 8px; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 25px; line-height: 1.32; padding: 16px 22px; border-radius: 24px 24px 6px 24px; white-space: pre-wrap; }}
  .reps {{ display: flex; flex-direction: column; gap: 14px; }}
  .rep {{ display: grid; grid-template-columns: 120px 40px auto; align-items: center; gap: 10px; }}
  .rep .st {{ font-size: 22px; font-weight: 700; color: #4d5059; text-align: right; }}
  .ans {{ background: #fff; border-radius: 20px 20px 20px 6px; padding: 7px 14px; font-size: 27px; font-weight: 800;
          box-shadow: 0 2px 8px rgba(0,0,0,0.08); white-space: nowrap; }}
  .ans.no {{ color: #c8372d; }} .ans.ok {{ color: #2f7d4f; }}
  .chart {{ display: block; margin-top: 18px; overflow: visible; }}
  .chart text {{ font-family: inherit; }}
  .pt {{ font-size: 23px; font-weight: 750; fill: #1d1d1f; }}
  .el {{ font-size: 21px; fill: #4d5059; }}
  .el.big {{ font-size: 23px; font-weight: 800; fill: #1d1d1f; }}
  .tk, .xl {{ font-size: 20px; fill: #6b6f78; }}
  .base {{ stroke: #d9dade; stroke-width: 1; }}
  .band {{ fill: #fbe7a6; opacity: 0.75; }}
  .tick {{ stroke: #b9781f; stroke-width: 3; }}
  .thr {{ stroke: #9a9da5; stroke-width: 1.5; stroke-dasharray: 6 5; }}
  .ln {{ fill: none; stroke-width: 3.2; stroke-linejoin: round; stroke-linecap: round; }}
  .ln.acc {{ stroke: #b9781f; }} .ln.llc {{ stroke: #2b62c9; }} .ln.loss {{ stroke: #8b8e96; }}
  circle.no {{ fill: #c8372d; stroke: #fbfaf8; stroke-width: 2.5; }} circle.ok {{ fill: #2f7d4f; stroke: #fbfaf8; stroke-width: 2.5; }}
  .cp {{ stroke-width: 3.5; }}
  .cp.llc.hit {{ fill: #2b62c9; stroke: #2b62c9; }} .cp.llc.miss {{ fill: #fbfaf8; stroke: #2b62c9; }}
  .cp.loss.hit {{ fill: #5d6068; stroke: #5d6068; }} .cp.loss.miss {{ fill: #fbfaf8; stroke: #5d6068; }}
  .legend {{ display: flex; gap: 28px; margin-top: 6px; font-size: 20px; color: #4d5059; align-items: center; flex-wrap: wrap; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 8px; }}
  .legend i {{ display: inline-block; width: 18px; height: 18px; border-radius: 50%; }}
  .legend i.band {{ border-radius: 3px; background: #fbe7a6; width: 30px; }}
  .legend i.hit {{ background: #2b62c9; }} .legend i.miss {{ border: 3.5px solid #2b62c9; }}
  .foot {{ display: flex; justify-content: space-between; border-top: 1px solid #e3e3e6; margin-top: 16px; padding-top: 12px; font-size: 20px; color: #7a7d86; }}
  .foot b {{ color: #1d1d1f; font-weight: 700; }}
</style>
</head>
<body>

<div class="head">{T["head"]}</div>
<div class="sub">{T["sub"]}</div>

<div class="ex">
  <div><div class="ql">{T["q_label"].format(task=LBL.lower(), n=TASK.get("n", 125))}</div><div class="bubble">{BUB}</div></div>
  <div class="reps">{reply(B, False)}{reply(A, True)}</div>
</div>
{CHART}
<div class="legend"><span><i class="band"></i>{T["band"]}</span><span><i class="hit"></i>bend at a skill jump</span><span><i class="miss"></i>bend elsewhere</span></div>
<div class="foot"><span>{T["foot_src"]}</span><b>{T["foot_by"]}</b></div>

<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <g id="robot">
      <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
      <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
      <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
      <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
      <circle cx="32" cy="51" r="3" fill="#e9f8ff"/><circle cx="54" cy="51" r="3" fill="#e9f8ff"/>
      <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    </g>
  </defs>
</svg>

</body>
</html>
"""
Path(sys.argv[2]).write_text(page)

plain = lambda s: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", H.unescape(s))).strip()
alt = (f"Figure 1. {plain(T['head'])}. {plain(T['sub'])} Example: one {LBL.lower()} test question, '{plain(ctx).replace(chr(10), ' / ')}'. "
       f"At step {step(B['idx'])} Olmicro-275M answers {ex['choices'][B['pred']].strip()} (wrong); at step "
       f"{step(A['idx'])} it answers {ex['choices'][A['pred']].strip()} (right). Three stacked charts over training "
       f"steps 0 to 38,000: the {LBL.lower()} score crosses its skill bar at step {step(TASK['e'])}; skill jumps of all "
       f"tasks are at steps {', '.join(step(e) for e in E)}. The LLC's 3 largest bends are at steps "
       f"{', '.join(step(c) for c in sorted(X['cp_llc']))}, {X['H_llc']} of them within one checkpoint of a skill jump. "
       f"The loss curve's 3 largest bends are at steps {', '.join(step(c) for c in sorted(X['cp_loss']))}, "
       f"{X['H_loss']} of them at a skill jump.").replace('"', "'")
(D / "alt.txt").write_text(alt + "\n")
print("ok", json.dumps(facts))
