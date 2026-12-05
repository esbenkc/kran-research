# Build Figure 1 HTML (Owain). Usage: python3 gen.py <fig1_data.json> <out.html>
# fig1_data.json comes from collect.py (real files) or mock_fixture.py (design only). Words live in text.json.
# The frozen example rule and the sources: README.md. Env: PREVIEW=1 allows mock data and [FILL] text;
# TEXT=<text json>; TIMELINE=0 drops the bends panel.
import html as H
import json
import os
import re
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
T = json.load(open(os.environ.get("TEXT") or D / "text.json"))
PREVIEW = os.environ.get("PREVIEW") == "1"
TIMELINE = os.environ.get("TIMELINE", "1") == "1"
SHARP = os.environ.get("SHARP", "1") == "1"
X = json.load(open(sys.argv[1]))
assert PREVIEW or not X["mock"], "mock data in a non-preview render"
assert PREVIEW or "[FILL" not in json.dumps(T), "fill every [FILL] in text.json"

N = len(X["steps"])
assert N == 39 and X["steps"] == [k * 1000 for k in range(N)], "PREREG 2(1): grid 0..38, every 1,000 steps"
GRID = X.get("grid_step", 1)  # 1 = full grid; 2 = even sub-grid (Felix #35133): hit if |c - e| <= 2


def bends(x, idx):
    """PREREG 2(5) on the points idx (full or even grid): 3 largest |2nd difference|, non-maximum suppression."""
    v = [x[i] for i in idx]
    assert None not in v, "a grid point without a value"
    size = {j: abs(v[j + 1] - 2 * v[j] + v[j - 1]) for j in range(1, len(v) - 1)}
    out = []
    while len(out) < 3:
        j = max((k for k in size if all(abs(k - c) > 1 for c in out)), key=lambda k: (size[k], -k))
        out.append(j)
    return [idx[j] for j in out]


E = sorted({ev["e"] for ev in X["events"]})
hit = lambda c: any(abs(c - e) <= GRID for e in E)
IDX = list(range(0, N, GRID))
SHARP = SHARP and TIMELINE and bool(X.get("hmax"))
if TIMELINE:
    for name in ("llc", "loss") + (("hmax",) if SHARP else ()):
        mine = bends(X[name], IDX)
        if X["mock"] and X[f"cp_{name}"] is None:
            X[f"cp_{name}"] = mine
        assert sorted(mine) == sorted(X[f"cp_{name}"]), (name, mine, X[f"cp_{name}"])  # re-applies the frozen rule
        h = sum(map(hit, mine))
        assert X[f"H_{name}"] in (None, h), (name, h, X[f"H_{name}"])
        X[f"H_{name}"] = h

TASK = X["task"]
LBL = T["labels"][TASK["name"]]
ex = X["example"]
B, A = ex["before"], ex["after"]
assert B["pred"] != ex["gold"] and A["pred"] == ex["gold"], "README rule: wrong before, right after"
step = lambda i: f"{X['steps'][i]:,}"
C = X["calib"]
used = C["used"]
err = C["kept"][used] - 1  # the reported reading of the setting used on Olmicro, relative to the truth
F = {"err": f"{abs(err) * 100:.0f}", "read": f"{C['kept'][used] * 100:.0f}", "true": f"{C['true'] / 1e6:.2f}",
     "wts": f"{C['n_params'] / 1e6:.0f}", "nset": len(C["curves"]), "nother": len(C["curves"]) - 1,
     "long_err": f"{abs(C['long']['rel_err']) * 100:.0f}" if C.get("long") else "", "task": LBL.lower(), "Task": LBL,
     "e_step": step(TASK["e"]) if TASK["e"] is not None else "", "before": step(B["idx"]), "after": step(A["idx"]),
     "win": f"{1000 * GRID:,}", "h_llc": X.get("H_llc"), "h_loss": X.get("H_loss"), "h_hmax": X.get("H_hmax"), "n": TASK.get("n", 125)}
fmt = lambda k: T[k].format(**F)


# ---------- known-answer chart: the walk's running reading as a share of the true value ----------
def known_answer():
    W, Hh, L, R, Tp, Bt = 580, 304, 70, 360, 16, 250
    xs = lambda s: L + (R - L) * s / C["steps"]
    ys = lambda v: Bt - (Bt - Tp) * v / 1.15
    o = [f'<rect class="pass" x="{L}" y="{ys(1.1):.1f}" width="{R - L}" height="{ys(0.9) - ys(1.1):.1f}"/>',
         f'<rect class="kept" x="{xs(C["burn"]):.1f}" y="{Bt - 8}" width="{xs(C["steps"]) - xs(C["burn"]):.1f}" height="8"/>']
    for v in (0, 0.5, 1.0):
        o.append(f'<text class="tk" x="{L - 10}" y="{ys(v) + 7:.1f}" text-anchor="end">{v:g}</text>')
    o.append(f'<line class="true" x1="{L}" x2="{R}" y1="{ys(1):.1f}" y2="{ys(1):.1f}"/>')
    o.append(f'<text class="el b" x="{R + 10}" y="{ys(1) + 4:.1f}">{fmt("ka_true")}</text>')
    o.append(f'<text class="el sm" x="{R + 10}" y="{ys(1) + 28:.1f}">{fmt("ka_pass")}</text>')
    o.append(f'<line class="base" x1="{L}" x2="{R}" y1="{Bt}" y2="{Bt}"/>')
    bl = C["block"]
    for k, v in sorted(C["curves"].items(), key=lambda kv: kv[0] == used):
        d = "M" + " L".join(f"{xs((j + 0.5) * bl):.1f},{ys(y):.1f}" for j, y in enumerate(v))
        o.append(f'<path class="wk {"used" if k == used else "oth"}" d="{d}"/>')
    yk = ys(C["kept"][used])
    o.append(f'<line class="kmean" x1="{xs(C["burn"]):.1f}" x2="{xs(C["steps"]):.1f}" y1="{yk:.1f}" y2="{yk:.1f}"/>')
    o.append(f'<text class="el b blue" x="{R + 10}" y="{yk + 30:.1f}">{fmt("ka_read")}</text>')
    o.append(f'<text class="el sm" x="{R + 10}" y="{yk + 54:.1f}">{fmt("ka_read2")}</text>')
    if C.get("long"):  # Vera's reported row: the same setting, 10x the steps (skeptic file, not a gate input)
        for j, part in enumerate(fmt("ka_ten").split("|")):
            o.append(f'<text class="el sm" x="{R + 10}" y="{yk + 84 + 23 * j:.1f}">{part}</text>')
    ylo = ys(C["curves"][min(C["curves"], key=lambda k: C["curves"][k][-1])][-1])
    o.append(f'<text class="el sm" x="{R + 10}" y="{min(ylo + 6, Bt - 2):.1f}">{fmt("ka_others")}</text>')
    if T.get("ka_y"):
        o.append(f'<text class="tk" transform="translate({L - 58},{(Tp + Bt) / 2:.1f}) rotate(-90)" text-anchor="middle">{fmt("ka_y")}</text>')
    for s in (0, C["burn"], C["steps"]):  # tick labels; 'averaged' sits between 100 and 300
        o.append(f'<text class="tk" x="{xs(s):.1f}" y="{Bt + 26}" text-anchor="middle">{s}</text>')
    o.append(f'<text class="tk" x="{(L + R) / 2:.1f}" y="{Bt + 50}" text-anchor="middle">{fmt("ka_x")}</text>')
    return f'<svg class="ka" width="{W}" height="{Hh}" viewBox="0 0 {W} {Hh}" overflow="visible">{"".join(o)}</svg>'


# ---------- timeline: skill score, LLC and loss over the 39 checkpoints ----------
def timeline():
    W, L, R = 1112, 8, 820
    PAN = [("acc", 110), ("llc", 120)] + ([("hmax", 100)] if SHARP else []) + [("loss", 90)]
    GT, GAP = 38, 20
    xs = lambda i: L + (R - L) * i / (N - 1)
    o, y0, lay = [], 0, {}
    for key, h in PAN:
        lay[key] = (y0 + GT, h)
        y0 += GT + h + GAP
    AX = y0 - GAP + 6
    spans = []
    for e in E:
        a, b = max(e - GRID, 0), min(e + GRID, N - 1)
        if spans and a <= spans[-1][1] + 1:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    for a, b in spans:
        for top, h in lay.values():
            x0, x1 = xs(a) - 6, xs(b) + 6
            o.append(f'<rect class="band" x="{x0:.1f}" y="{top - 6}" width="{x1 - x0:.1f}" height="{h + 6}"/>')

    def path(vals, idx, top, h, lo, hi):
        ys = lambda v: top + h - (v - lo) / (hi - lo) * h
        return ys, "M" + " L".join(f"{xs(i):.1f},{ys(vals[i]):.1f}" for i in idx)

    for key, h in PAN:
        top = lay[key][0]
        o.append(f'<text class="pt" x="{L}" y="{top - 14}">{H.escape(fmt("p_" + key))}</text>')
        o.append(f'<line class="base" x1="{L}" x2="{R}" y1="{top + h}" y2="{top + h}"/>')
        if key == "acc":
            ys, d = path(TASK["acc"], range(N), top, h, 0.0, 1.0)
            o.append(f'<line class="thr" x1="{L}" x2="{R}" y1="{ys(TASK["thr"]):.1f}" y2="{ys(TASK["thr"]):.1f}"/>')
            o.append(f'<text class="el sm" x="{R + 14}" y="{ys(TASK["thr"]) + 22:.1f}">{fmt("bar")}</text>')
            o.append(f'<path class="ln acc" d="{d}"/>')
            for k, ok in ((B, False), (A, True)):
                o.append(f'<circle class="{"ok" if ok else "no"}" cx="{xs(k["idx"]):.1f}" cy="{ys(TASK["acc"][k["idx"]]):.1f}" r="8"/>')
            o.append(f'<text class="el sm" x="{R + 14}" y="{ys(TASK["acc"][-1]) + 2:.1f}">{H.escape(LBL)}</text>')
        else:
            vals = X[key]
            have = [i for i in IDX if vals[i] is not None]
            lo, hi = min(vals[i] for i in have), max(vals[i] for i in have)
            lo, hi = lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)
            ys, d = path(vals, have, top, h, lo, hi)
            o.append(f'<path class="ln {key}" d="{d}"/>')
            for c in X[f"cp_{key}"]:
                o.append(f'<circle class="cp {key} {"hit" if hit(c) else "miss"}" cx="{xs(c):.1f}" cy="{ys(vals[c]):.1f}" r="9"/>')
            if key == "hmax" and sorted(X["cp_hmax"]) == sorted(X["cp_llc"]):
                o.append(f'<text class="el b blue" x="{R + 14}" y="{top + h / 2 - 4:.1f}">{fmt("same_llc")}</text>')
                o.append(f'<text class="el sm" x="{R + 14}" y="{top + h / 2 + 22:.1f}">{fmt("same_llc2")}</text>')
            else:
                o.append(f'<text class="el b" x="{R + 14}" y="{top + h / 2 - 4:.1f}">{fmt("hits_" + key)}</text>')
                o.append(f'<text class="el sm" x="{R + 14}" y="{top + h / 2 + 22:.1f}">{fmt("hits2")}</text>')
    for k in (0, 10, 20, 30, 38):
        o.append(f'<text class="tk" x="{xs(k):.1f}" y="{AX + 24}" text-anchor="middle">{X["steps"][k]:,}</text>')
    o.append(f'<text class="tk" x="{(L + R) / 2:.1f}" y="{AX + 50}" text-anchor="middle">{fmt("xlab")}</text>')
    return f'<svg class="chart" width="{W}" height="{AX + 58}" viewBox="0 0 {W} {AX + 58}">{"".join(o)}</svg>'


ROBOT = '<svg width="40" height="45" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def reply(k, ok):
    mark = "&#10003;" if ok else "&#10007;"
    lab = T["at_0"] if k["idx"] == 0 else T["at_after" if ok else "at_before"].format(step=step(k["idx"]))
    return (f'<div class="rep"><div class="st">{lab}</div>{ROBOT}<div class="ans {"ok" if ok else "no"}">'
            f'{H.escape(ex["choices"][k["pred"]].strip())} <span>{mark}</span></div></div>')


ctx = "\n".join(ex["shots"] + [ex["q"]]).strip()
BUB = "".join(f'<span class="shot">{H.escape(x)}</span>\n' for x in ex["shots"]) + f'<b>{H.escape(ex["q"].strip())}</b>'
HEAD = fmt("head")
HEAD_TXT = re.sub(r"<[^>]+>", "", H.unescape(HEAD))
TL = ""
if TIMELINE:
    TL = (f'<div class="card"><div class="ct">{fmt("tl_title")}</div><div class="cs">{fmt("tl_sub")}</div>{timeline()}'
          f'<div class="legend"><span><i class="band"></i>{fmt("lg_band")}</span><span><i class="hit"></i>{fmt("lg_hit")}</span>'
          f'<span><i class="miss"></i>{fmt("lg_miss")}</span></div></div>')
facts = {"E": E, "grid_step": GRID, "task": TASK["name"], "doc": ex["doc_id"], "before": B, "after": A,
         "calib_used": used, "calib_kept": C["kept"][used], "mock": X["mock"], "timeline": TIMELINE}
if TIMELINE:
    facts |= {k: X[k] for k in ("cp_llc", "cp_loss", "H_llc", "H_loss", "p")}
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
  .ansl {{ font-size: 25px; margin-top: 12px; line-height: 1.3; font-weight: 600; }}
  .ansl em {{ font-style: normal; font-weight: 800; color: #a35a00; }}
  .two {{ display: grid; grid-template-columns: 470px 1fr; gap: 18px; margin-top: 20px; }}
  .card {{ background: #f1f1f3; border-radius: 24px; padding: 18px 22px 16px; margin-top: 18px; }}
  .two .card {{ margin-top: 0; }}
  .ct {{ font-size: 25px; font-weight: 800; letter-spacing: -0.01em; line-height: 1.2; }}
  .cs {{ font-size: 22px; color: #5a5d66; margin-top: 6px; line-height: 1.3; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 26px; line-height: 1.32; padding: 14px 22px; border-radius: 24px 24px 6px 24px;
             white-space: pre-wrap; margin-top: 14px; font-variant-numeric: tabular-nums; }}
  .bubble .shot {{ opacity: 0.72; }}
  .bubble b {{ font-weight: 700; }}
  .reps {{ display: flex; flex-direction: column; gap: 12px; margin-top: 14px; }}
  .rep {{ display: grid; grid-template-columns: 220px 40px auto; align-items: center; gap: 10px; justify-content: start; }}
  .rep .st {{ font-size: 22px; font-weight: 700; color: #4d5059; text-align: right; line-height: 1.2; }}
  .ans {{ background: #fff; border-radius: 20px 20px 20px 6px; padding: 6px 14px; font-size: 27px; font-weight: 800;
          box-shadow: 0 2px 8px rgba(0,0,0,0.08); white-space: nowrap; }}
  .exn {{ font-size: 20px; color: #5a5d66; margin-top: 12px; line-height: 1.3; }}
  .ans.no {{ color: #c8372d; }} .ans.ok {{ color: #2f7d4f; }}
  svg text {{ font-family: inherit; }}
  .ka {{ display: block; margin-top: 10px; }}
  .chart {{ display: block; margin-top: 14px; overflow: visible; }}
  .pt {{ font-size: 23px; font-weight: 750; fill: #1d1d1f; }}
  .el {{ font-size: 23px; fill: #4d5059; }} .el.b {{ font-weight: 800; fill: #1d1d1f; }} .el.sm {{ font-size: 22px; }}
  .el.blue {{ fill: #2b62c9; }}
  .tk {{ font-size: 22px; fill: #6b6f78; }}
  .base {{ stroke: #c9cbd1; stroke-width: 1; }}
  .pass {{ fill: #dfe9d8; }}
  .kept {{ fill: #c9cbd1; }}
  .true {{ stroke: #1d1d1f; stroke-width: 2; stroke-dasharray: 7 5; }}
  .wk {{ fill: none; stroke-linejoin: round; stroke-linecap: round; }}
  .wk.oth {{ stroke: #a9acb3; stroke-width: 2; }} .wk.used {{ stroke: #2b62c9; stroke-width: 4.5; }}
  .kmean {{ stroke: #2b62c9; stroke-width: 2; stroke-dasharray: 3 4; }}
  .band {{ fill: #fbe7a6; opacity: 0.8; }}
  .thr {{ stroke: #9a9da5; stroke-width: 1.5; stroke-dasharray: 6 5; }}
  .ln {{ fill: none; stroke-width: 3.2; stroke-linejoin: round; stroke-linecap: round; }}
  .ln.acc {{ stroke: #b9781f; }} .ln.llc {{ stroke: #2b62c9; }} .ln.loss, .ln.hmax {{ stroke: #8b8e96; }}
  circle.no {{ fill: #c8372d; stroke: #f1f1f3; stroke-width: 2.5; }} circle.ok {{ fill: #2f7d4f; stroke: #f1f1f3; stroke-width: 2.5; }}
  .cp {{ stroke-width: 3.5; }}
  .cp.llc.hit {{ fill: #2b62c9; stroke: #2b62c9; }} .cp.llc.miss {{ fill: #f1f1f3; stroke: #2b62c9; }}
  .cp.loss.hit, .cp.hmax.hit {{ fill: #5d6068; stroke: #5d6068; }} .cp.loss.miss, .cp.hmax.miss {{ fill: #f1f1f3; stroke: #5d6068; }}
  .legend {{ display: flex; gap: 24px; margin-top: 4px; font-size: 22px; color: #4d5059; align-items: center; flex-wrap: wrap; }}
  .legend span {{ display: inline-flex; align-items: center; gap: 8px; }}
  .legend i {{ display: inline-block; width: 18px; height: 18px; border-radius: 50%; }}
  .legend i.band {{ border-radius: 3px; background: #fbe7a6; width: 30px; }}
  .legend i.hit {{ background: #2b62c9; }} .legend i.miss {{ border: 3.5px solid #2b62c9; }}
  .foot {{ display: flex; justify-content: space-between; border-top: 1px solid #e3e3e6; margin-top: 16px; padding-top: 12px; font-size: 20px; color: #7a7d86; gap: 20px; }}
  .foot b {{ color: #1d1d1f; font-weight: 700; white-space: nowrap; }}
</style>
</head>
<body>

<div class="head">{HEAD}</div>
<div class="sub">{fmt("sub")}</div>
<div class="ansl">{fmt("answer")}</div>

<div class="two">
  <div class="card"><div class="ct">{fmt("ex_title")}</div><div class="cs">{fmt("ex_sub")}</div>
    <div class="bubble">{BUB}</div>
    <div class="reps">{reply(B, False)}{reply(A, True)}</div>{f'<div class="exn">{fmt("ex_note")}</div>' if T.get("ex_note") else ""}</div>
  <div class="card"><div class="ct">{fmt("ka_title")}</div><div class="cs">{fmt("ka_sub")}</div>{known_answer()}</div>
</div>
{TL}
<div class="foot"><span>{fmt("foot_src")}</span><b>{T["foot_by"]}</b></div>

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
alt = (f"Figure 1. {plain(HEAD)}. {plain(fmt('sub'))} {plain(fmt('answer'))} Left: one {LBL.lower()} test question, "
       f"'{' / '.join(x.strip() for x in ex['shots'] + [ex['q']])}'. At {plain(T['at_0'] if B['idx'] == 0 else T['at_before'].format(step=step(B['idx'])))} Olmicro-275M answers "
       f"{ex['choices'][B['pred']].strip()} (wrong); at {plain(T['at_after'].format(step=step(A['idx'])))} it answers "
       f"{ex['choices'][A['pred']].strip()} (right). Right: on a test network with {F['wts']} million weights and a known "
       f"learning coefficient of {F['true']} million, the walk's reading climbs over 300 steps in all {F['nset']} settings "
       f"and is still climbing at the end; none comes within 10%. The setting used on Olmicro reads {F['read']}% of the "
       f"true value" + (f", and the standard estimate of a walk 10 times longer came within {F['long_err']}% of it." if C.get("long") else "."))
if TIMELINE:
    st = lambda cs: ", ".join(step(c) for c in sorted(cs))
    alt += (f" Bottom, not scored: over midtraining steps 0 to 38,000, the {LBL.lower()} score crosses its halfway mark at "
            f"step {F['e_step']}; the 8 tasks cross their halfway marks at steps {st(E)}. The untested LLC's 3 sharpest "
            f"bends are at steps {st(X['cp_llc'])}, {X['H_llc']} of them within {F['win']} steps of a skill jump; the "
            f"loss curve's are at steps {st(X['cp_loss'])}, {X['H_loss']} of them within {F['win']} steps of one.")
    if SHARP:
        alt += (f" The sharpness of the loss (its steepest curvature) bends at steps {st(X['cp_hmax'])}"
                + (", the same 3 steps as the LLC." if sorted(X['cp_hmax']) == sorted(X['cp_llc']) else "."))
(D / "alt.txt").write_text(alt.replace('"', "'") + "\n")
print("ok", json.dumps(facts))
