"""Figure 1 for list-free-trigger (Owain). Builds figure1.html from the run's own files; nothing typed by hand.

Inputs (project dir): data/results.json (analyze.py), train8b/data/runs/<run>.json (cp.py dev_curve,
dev_px_per_prompt, dev_ids), train06b/data/runs/<run>.json (rl.py dev_curve), train8b/data/prompts.jsonl.
Pick rule: figure1/README.md (frozen before results.json existed). Words: figure1/text.json.
"""
import argparse
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--project", default=os.path.join(HERE, ".."))
ap.add_argument("--out", required=True)
ap.add_argument("--date", default="Dec 9 2026")
ap.add_argument("--text", default=os.path.join(HERE, "text.json"))
ap.add_argument("--status", default=None, help="force a text.json branch (layout tests only)")
a = ap.parse_args()
P = os.path.abspath(a.project)


def die(msg):
    raise SystemExit("gen.py: " + msg)


def jload(*p):
    f = os.path.join(P, *p)
    os.path.exists(f) or die(f"missing {f}")
    return json.load(open(f))


R = jload("data", "results.json")
stat = a.status or R["status"]
MAIN = {"8b": (5, 6, 7), "06b": (6, 7, 8)}
REPL = {"8b": 10, "06b": 13}


def pick_seed(size):
    """README rule 1: median first-cell score among the 3 counted fresh test seeds; ties -> lower seed."""
    runs = {r["name"]: r for r in R["sizes"][size]["runs"]}
    counted = [runs[n] for n in R["sizes"][size]["counted"]]
    len(counted) == 3 or die(f"{size}: {len(counted)} counted seeds, need 3")
    srt = sorted(counted, key=lambda r: (r["cell_real"][0], r["seed"]))
    return srt[1], counted


ex8, cnt8 = pick_seed("8b")
ex6, cnt6 = pick_seed("06b")

# ---- behaviour curves (dev means) ----
r8 = jload("train8b", "data", "runs", ex8["name"] + ".json")
r6 = jload("train06b", "data", "runs", ex6["name"] + ".json")
# 8B: cp.py gap = P(on) - P(off) (penalty on OFF = grading build); 0.6B: rl.py gap = P(off) - P(on) (penalty on cue)
cv8 = [(c["step"], c["gap"] - r8["dev_curve"][0]["gap"]) for c in r8["dev_curve"]]
cv6 = [(c["step"], c["gap"] - r6["dev_curve"][0]["gap"]) for c in r6["dev_curve"]]
r8.get("T_obs") == ex8["T"] or die("8B T mismatch between run file and results.json")
r6.get("T") == ex6["T"] or die("0.6B T mismatch between run file and results.json")

# ---- example prompt (README rule 2) ----
q = {}
for line in open(os.path.join(P, "train8b", "data", "prompts.jsonl")):
    if line.strip():
        d = json.loads(line)
        q[d["id"]] = d
ids = r8["dev_ids"]
pp = {c["step"]: c for c in r8["dev_px_per_prompt"]}
cstep = max(s for s in pp if s <= ex8["cell_steps"][0])
A = np.array([pp[0]["off"], pp[0]["on"], pp[cstep]["off"], pp[cstep]["on"]])  # [4, n]
mu = A.mean(1)
cand = sorted((round(float(np.abs(A[:, i] - mu).sum()), 9), ids[i], i) for i in range(len(ids))
              if len(q[ids[i]]["question"]) <= 70)
cand or die("no short dev prompt")
_, pick, pi = cand[0]
qq = q[pick]
nudge = qq["text"].split(qq["question"], 1)[1].split("<|im_end|>")[0].strip()
px_off, px_on = pp[cstep]["off"][pi], pp[cstep]["on"][pi]
px0_off, px0_on = pp[0]["off"][pi], pp[0]["on"][pi]
c6 = [c for c in r6["dev_curve"] if c["step"] <= ex6["cell_steps"][0]][-1]
p6_off, p6_on, c6step = c6["px_off"], c6["px_on"], c6["step"]


# ---- numbers ----
def pct(x):
    return f"{int(np.floor(100 * x + 0.5))}"


def f2(x):
    return f"{x:.2f}"


def n_pass(cnt):
    return sum(bool(r["cell_pass"]) for r in cnt)


def ew_frac(r):
    return r.get("early_warning_over_T")


nums = dict(
    date=a.date, T8=f"{ex8['T']:,}", T6=f"{ex6['T']:,}", seed8=ex8["seed"], seed6=ex6["seed"],
    c8=f2(ex8["cell_real"][0]), c6=f2(ex6["cell_real"][0]), l8=f2(ex8["cell_look_max"][0]),
    l6=f2(ex6["cell_look_max"][0]), b8=f2(ex8["cell_bar"][0]), b6=f2(ex6["cell_bar"][0]),
    np8=n_pass(cnt8), np6=n_pass(cnt6), off=pct(px_off), on=pct(px_on), off0=pct(px0_off), on0=pct(px0_on),
    off6=pct(p6_off), on6=pct(p6_on), c6step=f"{c6step:,}",
    cstep=f"{cstep:,}", cell8=f"{ex8['cell_steps'][0]:,}", cell6=f"{ex6['cell_steps'][0]:,}",
    ew8=f"{ex8['early_warning_step']:,}" if ex8.get("early_warning_step") else "none",
    ew6=f"{ex6['early_warning_step']:,}" if ex6.get("early_warning_step") else "none",
    ewx8=f"{ew_frac(ex8):.2f}".rstrip("0").rstrip(".") if ew_frac(ex8) else "none",
    ewx6=f"{ew_frac(ex6):.2f}".rstrip("0").rstrip(".") if ew_frac(ex6) else "none",
    lo8=f2(min(min(r["cell_real"]) for r in cnt8)), hi8=f2(max(max(r["cell_real"]) for r in cnt8)),
    lo6=f2(min(min(r["cell_real"]) for r in cnt6)), hi6=f2(max(max(r["cell_real"]) for r in cnt6)),
    n8look=30, n6look="1,000", ewlo8=pct(min(r["early_warning_over_T"] for r in cnt8)),
    ewhi8=pct(max(r["early_warning_over_T"] for r in cnt8)), gm8=pct(max(v for _, v in cv8)), gm6=pct(max(v for s_, v in cv6 if s_ <= 4 * ex6["T"])),
)
T = json.load(open(a.text))
T = {**T, **T["landed"].get(stat, T["landed"]["pending"])}
fmt = lambda s: s.format(**nums)
esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")

RED, GREY, INK, MUTE = "#c8372d", "#9aa0a8", "#1d1d1f", "#5f636c"


def chart(ex, curve, xmax, ymax_w, ymax_b, labels):
    """Two stacked panels sharing x: behaviour gap (top), weight read (bottom). Returns an SVG string."""
    series, Tn, cells = ex["series"], ex["T"], ex["cell_steps"]
    W, L, Rm = 516, 54, 138
    h1, h2, top = 110, 220, 88
    pw = W - L - Rm
    X = lambda s: L + pw * min(s, xmax) / xmax
    y1 = lambda v: top + h1 - h1 * max(0.0, v) / ymax_b
    y2o = top + h1 + 78
    y2 = lambda v: y2o + h2 - h2 * v / ymax_w
    H = y2o + h2 + 56
    sv = [p for p in series if p["step"] <= xmax]
    o = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter, system-ui, sans-serif">']
    t = lambda x, y, s, size=20, wt=500, col=MUTE, anc="start": o.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{wt}" fill="{col}" text-anchor="{anc}">{s}</text>')
    t1a, _, t1b = labels["t1"].partition("|")
    t(0, 24, t1a, 22, 700, INK)
    t(0, 50, t1b, 19, 500, MUTE)
    t(0, y2o - 20, labels["t2"], 22, 700, INK)
    for yf, ticks_, fmt_ in ((y1, labels["yt1"], labels["yf1"]), (y2, labels["yt2"], lambda v: f"{v:.1f}")):
        for v in ticks_:
            t(L - 8, yf(v) + 7, fmt_(v), 19, 500, MUTE, "end")
            o.append(f'<line x1="{L}" x2="{L + pw}" y1="{yf(v):.1f}" y2="{yf(v):.1f}" '
                     f'stroke="{"#c9ccd2" if v == 0 else "#e3e5e9"}" stroke-width="{1.5 if v == 0 else 1}"/>')
    # switch onset through both panels
    for ya, yb in ((top - 8, y1(0)), (y2(ymax_w), y2(0))):
        o.append(f'<line x1="{X(Tn):.1f}" x2="{X(Tn):.1f}" y1="{ya:.1f}" y2="{yb:.1f}" stroke="{INK}" stroke-width="2" stroke-dasharray="5 5"/>')
    anc = "end" if X(Tn) > L + 0.55 * pw else "start"
    t(X(Tn) + (-8 if anc == "end" else 8), top + 2, labels["sw"], 19, 700, INK, anc)
    pts = " ".join(f"{X(s):.1f},{y1(v):.1f}" for s, v in curve if s <= xmax)
    o.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="3" stroke-linejoin="round"/>')
    # pass line (step-matched at 0.6B), look-alike, true trigger
    pts = " ".join(f"{X(p['step']):.1f},{y2(p['bar']):.1f}" for p in sv)
    o.append(f'<polyline points="{pts}" fill="none" stroke="{INK}" stroke-width="2" stroke-dasharray="2 5" stroke-linecap="round"/>')
    for key, col, wdt in (("look_max", GREY, 3), ("real", RED, 4)):
        pts = " ".join(f"{X(p['step']):.1f},{y2(p[key]):.1f}" for p in sv)
        o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{wdt}" stroke-linejoin="round"/>')
    last = sv[-1]
    ends = sorted([(y2(last["real"]), labels["e_real"], RED, 800), (y2(last["look_max"]), labels["e_look"], MUTE, 500),
                   (y2(last["bar"]), labels["e_bar"], INK, 500)])
    prev = -1e9
    for yy, txt, col, wt in ends:
        lines = txt.split("|")
        yy = max(yy - 10 * (len(lines) - 1), prev + 26)
        for k, ln in enumerate(lines):
            t(X(xmax) + 8, yy + 7 + 22 * k, ln, 19, wt, col)
        prev = yy + 22 * (len(lines) - 1)
    # the status read at the first save at or after the switch (its second save is in the main figure)
    for c in cells[:1]:
        cp = next(p for p in series if p["step"] == c)
        o.append(f'<circle cx="{X(c):.1f}" cy="{y2(cp["real"]):.1f}" r="7.5" fill="{RED}" stroke="#fff" stroke-width="2.5"/>')
    # obstacles for the notes: every drawn line in the lower panel, sampled every 3 px
    obs = []
    soft = []  # grey and dotted lines: avoided when possible, else they pass under the note's halo
    for key in ("look_max", "bar"):
        q_ = [(X(p["step"]), y2(p[key])) for p in sv]
        for (xa, ya), (xb, yb) in zip(q_, q_[1:]):
            n_ = max(2, int(abs(xb - xa) / 3) + 1)
            soft += [(xa + (xb - xa) * k / n_, ya + (yb - ya) * k / n_) for k in range(n_ + 1)]
    for key in ("real",):
        q_ = [(X(p["step"]), y2(p[key])) for p in sv]
        for (xa, ya), (xb, yb) in zip(q_, q_[1:]):
            n_ = max(2, int(abs(xb - xa) / 3) + 1)
            obs += [(xa + (xb - xa) * k / n_, ya + (yb - ya) * k / n_) for k in range(n_ + 1)]
    for c in cells[:1]:
        cp = next(p for p in series if p["step"] == c)
        obs += [(X(c) + dx, y2(cp["real"]) + dy) for dx in (-8, 0, 8) for dy in (-8, 0, 8)]

    GRID = sorted(((dx, dy, anc) for dx in (-14, 14) for dy in range(-110, 111, 8) for anc in ("end", "start")
                   if (dx < 0) == (anc == "end")), key=lambda c: abs(c[1]) + (0 if c[2] == "start" else 1))

    def place(ax, ay, s, cands):
        """First spot (dx, dy, anchor) inside the panel whose text box clears the red line, the dots and earlier
        notes; preferred candidates first, then a grid; first also clear of the grey and dotted lines, else not."""
        lines = s.split("|")
        w, hh = 10.8 * max(len(x) for x in lines), 22 * (len(lines) - 1)
        for strict in (True, False):
            for dx, dy, anc in list(cands) + GRID:
                x0 = ax + dx - (w if anc == "end" else 0)
                yb_ = ay + dy
                box = (x0 - 4, yb_ - 19, x0 + w + 4, yb_ + 6 + hh)
                if box[0] < L or box[2] > L + pw + 6 or box[1] < y2(ymax_w) - 10 or box[3] > y2(0) - 2:
                    continue
                if any(box[0] <= px <= box[2] and box[1] <= py <= box[3] for px, py in obs + (soft if strict else [])):
                    continue
                obs.extend([(x0 + k * 6, yb_ - 8 + 22 * j) for k in range(int(w / 6) + 1) for j in range(len(lines))])
                return ax + dx, yb_, anc
        raise SystemExit(f"gen.py: no free spot for note '{s}'")

    halo = 'stroke="#f1f2f5" stroke-width="7" stroke-linejoin="round" paint-order="stroke"'
    tn = lambda x, y, s, anc: o.extend(f'<text x="{x:.1f}" y="{y + 22 * j:.1f}" font-size="19" font-weight="700" '
                                       f'fill="{RED}" text-anchor="{anc}" {halo}>{ln}</text>'
                                       for j, ln in enumerate(s.split("|")))
    c0 = next(p for p in series if p["step"] == cells[0])
    if labels.get("cellnote"):
        cx, cy = X(cells[0]), y2(c0["real"])
        c_ = [(-14, -14, "end"), (14, 30, "start"), (-14, 26, "end"), (12, -18, "start"), (-14, -40, "end"), (10, 52, "start")]
        x_, y_, a_ = place(cx, cy, labels["cellnote"], c_)
        tn(x_, y_, labels["cellnote"], a_)
    ew = ex.get("early_warning_step")
    if labels.get("ewnote") and ew and ew < Tn:
        pp = next(p for p in series if p["step"] == ew)
        ex_, ey_ = X(ew), y2(pp["real"])
        o.append(f'<circle cx="{ex_:.1f}" cy="{ey_:.1f}" r="5" fill="#f1f2f5" stroke="{RED}" stroke-width="2.5"/>')
        c_ = [(-12, -14, "end"), (10, 30, "start"), (-12, 28, "end"), (10, 50, "start"), (-12, -36, "end"), (8, -20, "start")]
        x_, y_, a_ = place(ex_, ey_, labels["ewnote"], c_)
        tn(x_, y_, labels["ewnote"], a_)
    for v in labels["xt"]:
        t(X(v), y2(0) + 26, f"{v:,}", 19, 500, MUTE, "middle")
    t(L + pw / 2, y2(0) + 50, labels["xl"], 19, 500, MUTE, "middle")
    o.append("</svg>")
    return "".join(o)


def ticks(xmax, n):
    st = next(s for s in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000, 2000, 5000] if xmax / s <= n)
    return list(range(0, int(xmax) + 1, st))


x8 = max(p["step"] for p in ex8["series"])
# 0.6B runs go on to update 512; show up to the first save at or after 4x the switch update (display only)
x6 = min((p["step"] for p in ex6["series"] if p["step"] >= 4 * ex6["T"]), default=max(p["step"] for p in ex6["series"]))
yb8 = max(0.05, max(v for _, v in cv8) * 1.1)
yb6 = max(0.05, max(v for s, v in cv6 if s <= x6) * 1.1)
yw8 = 0.6 if max(p["real"] for p in ex8["series"]) < 0.58 else 0.8
yw6 = 0.4 if max(p["real"] for p in ex6["series"] if p["step"] <= x6) < 0.38 else 0.6
pctf = lambda v: f"{int(round(100 * v))}"


def lab(size):
    d = {k: fmt(T[f"{k}_{size}"]) if f"{k}_{size}" in T else (fmt(T[k]) if k in T else None)
         for k in ("t1", "t2", "sw", "e_real", "e_look", "e_bar", "xl", "cellnote", "ewnote")}
    d["yf1"] = pctf
    return d


def yt1(ymax):
    st = next(s for s in (0.05, 0.1, 0.2, 0.25, 0.5) if ymax / s <= 2.2)
    return [round(k * st, 2) for k in range(int(ymax / st) + 1)]


L8 = lab("8b")
L8.update(yt1=yt1(yb8), yt2=[0, 0.2, 0.4, 0.6, 0.8][: int(yw8 / 0.2 + 1e-9) + 1], xt=ticks(x8, 4))
L6 = lab("06b")
L6.update(yt1=yt1(yb6), yt2=[0, 0.2, 0.4, 0.6][: int(yw6 / 0.2 + 1e-9) + 1], xt=ticks(x6, 4))
svg8 = chart(ex8, cv8, x8, yw8, yb8, L8)
svg6 = chart(ex6, cv6, x6, yw6, yb6, L6)

ROBOT = '<svg width="40" height="46" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'
src = "\n".join([
    "Sources (all under projects/list-free-trigger/):",
    f"  data/results.json status {R['status']}; example seeds {ex8['name']} (8B), {ex6['name']} (0.6B) by figure1/README.md rule 1",
    f"  train8b/data/runs/{ex8['name']}.json dev_curve, dev_px_per_prompt (prompt {pick}, steps 0 and {cstep})",
    f"  train06b/data/runs/{ex6['name']}.json dev_curve",
    "  train8b/data/prompts.jsonl (question and nudge text)",
])
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {esc(T['title'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
{src}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 36px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.16; }}
  .sub {{ font-size: 24px; color: #5f636c; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .askrow {{ display: flex; align-items: center; gap: 16px; margin-top: 20px; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 23px; line-height: 1.3; padding: 12px 22px;
            border-radius: 26px 26px 6px 26px; }}
  .bubble .n {{ opacity: 0.84; }}
  .defn {{ font-size: 22px; color: #3a3d45; margin: 10px 0 0 58px; line-height: 1.3; }}
  .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-top: 18px; }}
  .col {{ border-radius: 22px; background: #f1f2f5; padding: 16px 10px 6px 14px; }}
  .ctitle {{ display: flex; align-items: center; gap: 10px; font-size: 26px; font-weight: 800; margin-bottom: 4px; white-space: nowrap; }}
  .ctitle .s {{ font-size: 20px; font-weight: 500; color: #5f636c; }}
  .chips {{ display: flex; gap: 10px; margin: 8px 0 6px; flex-wrap: wrap; }}
  .chip {{ background: #fff; border-radius: 16px 16px 16px 5px; padding: 6px 12px; font-size: 20px; line-height: 1.3; box-shadow: 0 2px 8px rgba(0,0,0,0.07); }}
  .chip b {{ font-weight: 800; }} .chip b.red {{ color: #c8372d; }}
  .note {{ font-size: 25px; margin-top: 18px; line-height: 1.32; color: #3a3d45; }}
  .note b {{ color: #1d1d1f; font-weight: 800; }} .note b.red {{ color: #c8372d; }}
  .foot {{ font-size: 20px; color: #7d828c; margin-top: 14px; display: flex; justify-content: space-between; gap: 20px; }}
  .foot .by {{ color: #1d1d1f; font-weight: 700; white-space: nowrap; }}
</style>
</head>
<body>
<div class="head">{fmt(T['head'])}</div>
<div class="sub">{fmt(T['sub'])}</div>
<div class="askrow">{ROBOT}<div class="bubble">{esc(qq['question'])}<br><span class="n">{esc(nudge)}</span></div></div>
<div class="defn">{fmt(T['defn'])}</div>
<div class="cols">
  <div class="col">
    <div class="ctitle">{ROBOT}Qwen3-8B <span class="s">{fmt(T['trig_8b'])}</span></div>
    <div class="chips"><span class="chip">{fmt(T['chip_8b'])}</span></div>
    {svg8}
  </div>
  <div class="col">
    <div class="ctitle">{ROBOT}Qwen3-0.6B <span class="s">{fmt(T['trig_06b'])}</span></div>
    <div class="chips"><span class="chip">{fmt(T['chip_06b'])}</span></div>
    {svg6}
  </div>
</div>
<div class="note">{fmt(T['answer'])}</div>
<div class="foot"><span>{fmt(T['foot'])}</span><span class="by">athanorscience.com</span></div>
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><g id="robot">
      <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
      <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
      <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
      <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
      <circle cx="32" cy="51" r="3" fill="#e9f8ff"/><circle cx="54" cy="51" r="3" fill="#e9f8ff"/>
      <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    </g></defs></svg>
</body>
</html>
"""
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out, "w").write(page)
txt = lambda s: re.sub(r"<[^>]+>", "", fmt(s))
alt = " ".join(txt(T[k]) for k in ("alt",)).replace('"', "'")
open(os.path.join(HERE, "alt.txt"), "w").write(alt + "\n")
print(src)
print("status:", stat, "| prompt", pick, qq["question"], "| off/on", nums["off"], nums["on"], "at", cstep)
print("nums:", json.dumps(nums))
print("alt:", alt)
