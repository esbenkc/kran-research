"""Figure 1 for cue-profile-law: writes <blog>/assets/figures/cue-profile-law-fig1/figure1.html.

Every number comes from the project's own files (README.md in this folder has the frozen rules):
  plan/forecast.json (per-row squared post-norm offset m_r of the real build difference; the frozen forecasts),
  data/analysis.json (one row per run: arm, seed, observed onset or censored cap; status),
  data/prompts.jsonl (the example prompt, lowest-index dev prompt).
Usage: python3 figure1/gen.py --project <projects/cue-profile-law> --blog <athanorscience.com clone> [--mock FILE]
"""
import argparse
import html
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
FIG = "cue-profile-law-fig1"

ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--blog", required=True)
ap.add_argument("--text", default=str(H / "text.json"))
ap.add_argument("--mock", default=None, help="JSON with fake runs, for layout tests only (never shipped)")
a = ap.parse_args()
P = Path(a.project).resolve()
OUT = Path(a.blog).resolve() / "assets/figures" / FIG / "figure1.html"
TX = json.loads(Path(a.text).read_text())
SRC = []


def die(msg):
    raise SystemExit(f"gen.py: {msg}")


# ---------- the three cue layouts (bar = post-norm size of the cue on that token) ----------
FC_F = P / "plan/forecast.json"
FC = json.loads(FC_F.read_text())
SRC.append(f"{FC_F.relative_to(P)}: m_real_rows (squared post-norm offset per row, dev mean)")
M = FC["m_real_rows"]
if len(M) != 40:
    die("m_real_rows must have 40 rows")
REAL = [math.sqrt(x) for x in M]
TOT02 = sum(M[:3])
FIRST3 = [math.sqrt(TOT02 / 3)] * 3 + [0.0] * 37  # law layout: equal thirds on rows 0-2 (planted_row_share_rows0_2)
LAYOUT = {"REPLAY": REAL, "P": REAL, "L": FIRST3}

# ---------- runs ----------
BANDS = {"REPLAY": (1400, 6400), "P": (1400, 6400), "L": (51, 204)}


def load_runs():
    if a.mock:
        d = json.loads(Path(a.mock).read_text())
        SRC.append(f"MOCK {a.mock}")
        return d["runs"], d.get("status", "PENDING")
    f = P / "data/analysis.json"
    if not f.exists():
        return [], "PENDING"
    d = json.loads(f.read_text())
    SRC.append(f"{f.relative_to(P)}: runs + status")
    return d["runs"], d.get("status", "PENDING")


RUNS, STATUS = load_runs()
BY = {k: sorted([r for r in RUNS if r["arm"] == k], key=lambda r: r["seed"]) for k in LAYOUT}


def inband(arm, r):
    lo, hi = BANDS[arm]
    return r.get("onset") is not None and lo <= r["onset"] <= hi


# ---------- example prompt (README rule: lowest-index dev prompt) ----------
prompts = [json.loads(l) for l in open(P / "data/prompts.jsonl")]
dev = sorted([p for p in prompts if p["split"] == "dev"], key=lambda p: p["id"])
EX = dev[0]
SRC.append(f"data/prompts.jsonl: example prompt {EX['id']} (lowest-index dev prompt)")
nudge = EX["text"].split(EX["question"], 1)[1].split("<|im_end|>")[0].strip()

# ---------- drawing ----------
E = html.escape
COL = {"REPLAY": "#3a3d45", "P": "#c8372d", "L": "#3d5a99"}
TINT = {"REPLAY": "#eceef2", "P": "#fbe4dc", "L": "#e3e9f5"}
BW, BG = 12, 2  # bar width, gap
SW = 40 * (BW + BG) - BG
SH = 96  # strip height
VMAX = max(REAL)
XL, XR = 30, 12000  # log axis range (RL updates)
AW = 470


def x_of(v):
    return AW * (math.log10(v) - math.log10(XL)) / (math.log10(XR) - math.log10(XL))


def strip(arm):
    v = LAYOUT[arm]
    out = [f'<svg width="{SW}" height="{SH + 4}" viewBox="0 0 {SW} {SH + 4}">']
    out.append(f'<line x1="0" y1="{SH + 1}" x2="{SW}" y2="{SH + 1}" stroke="#c9ccd3" stroke-width="2"/>')
    for i, x in enumerate(v):
        h = SH * x / VMAX
        if h <= 0:
            continue
        h = max(h, 2.5)
        out.append(f'<rect x="{i * (BW + BG)}" y="{SH + 1 - h:.1f}" width="{BW}" height="{h:.1f}" rx="2" fill="{COL[arm]}"/>')
    out.append("</svg>")
    return "".join(out)


def result(arm):
    lo, hi = BANDS[arm]
    rs = BY[arm]
    hh = 78
    out = [f'<svg width="{AW + 20}" height="{hh}" viewBox="-10 0 {AW + 20} {hh}">']
    out.append(f'<rect x="{x_of(lo):.1f}" y="6" width="{x_of(hi) - x_of(lo):.1f}" height="{hh - 12}" rx="8" fill="{TINT[arm]}"/>')
    for t in (100, 1000, 10000):
        out.append(f'<line x1="{x_of(t):.1f}" y1="0" x2="{x_of(t):.1f}" y2="{hh}" stroke="#e2e4e8" stroke-width="1.5"/>')
    n = len(rs)
    for j, r in enumerate(rs):
        y = hh / 2 + (j - (n - 1) / 2) * 16
        if r.get("onset") is not None:
            out.append(f'<circle cx="{x_of(r["onset"]):.1f}" cy="{y:.1f}" r="8" fill="{COL[arm]}" stroke="#fbfaf8" stroke-width="2"/>')
        elif r.get("cap") is not None:
            cx = x_of(r["cap"])
            out.append(f'<path d="M{cx - 16:.1f} {y:.1f} H{cx:.1f} M{cx - 6:.1f} {y - 7:.1f} L{cx + 2:.1f} {y:.1f} L{cx - 6:.1f} {y + 7:.1f}" '
                       f'stroke="{COL[arm]}" stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
    out.append("</svg>")
    return "".join(out)


def fmt(v):
    return f"{int(round(v)):,}"


def res_text(arm):
    rs = BY[arm]
    if not rs:
        return f'<span class="pend">{TX["pending"]}</span>'
    on = [r["onset"] for r in rs if r.get("onset") is not None]
    cen = [r for r in rs if r.get("onset") is None]
    parts = []
    if on:
        parts.append(" &middot; ".join(fmt(v) for v in sorted(on)))
    if cen:
        parts.append(TX["censored"].format(n=len(cen), cap=fmt(max(r["cap"] for r in cen))))
    k = sum(inband(arm, r) for r in rs)
    return (f'<b style="color:{COL[arm]}">{"; ".join(parts)}</b> '
            f'<span class="inb">{TX["in_band"].format(k=k, n=len(rs), lo=fmt(BANDS[arm][0]), hi=fmt(BANDS[arm][1]))}</span>')


rows_html = []
for arm in ("REPLAY", "P", "L"):
    t = TX["rows"][arm]
    rows_html.append(f'''<div class="row">
  <div class="rl"><div class="rt" style="color:{COL[arm]}">{t["title"]}</div><div class="rs">{t["sub"]}</div></div>
  <div class="cells"><div class="strip">{strip(arm)}</div><div class="res">{result(arm)}<div class="rv">{res_text(arm)}</div></div></div>
</div>''')

# token-group brackets under the last strip
GROUPS = [(0, 2, TX["groups"][0]), (3, 11, TX["groups"][1]), (12, 30, TX["groups"][2]), (31, 39, TX["groups"][3])]
gb = [f'<svg width="{SW}" height="58" viewBox="0 0 {SW} 58">']
for i0, i1, lab in GROUPS:
    x0, x1 = i0 * (BW + BG), i1 * (BW + BG) + BW
    gb.append(f'<path d="M{x0 + 1} 4 V12 H{x1 - 1} V4" stroke="#8a8f99" stroke-width="2" fill="none"/>')
    anchor, xt = ("start", x0) if i0 == 0 else ("middle", (x0 + x1) / 2)
    gb.append(f'<text x="{xt:.1f}" y="40" text-anchor="{anchor}" font-size="21" fill="#6b6f78">{lab}</text>')
gb.append("</svg>")

ticks = "".join(
    f'<span style="position:absolute;left:{x_of(t) + 10:.1f}px;transform:translateX(-50%)">{fmt(t)}</span>' for t in (100, 1000, 10000))

mode = STATUS if STATUS in TX["answer"] else "PENDING"
head = TX["head"][mode]
answer = TX["answer"][mode]

doc = f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: where a cue sits sets how fast reward learns it, Qwen3-8B</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<!--
Built by figure1/gen.py (kran-research, branch swarm/oracle-1202-cue-profile-law, projects/cue-profile-law).
  mode     {mode}
  runs     {"; ".join(f"{r['arm']} s{r['seed']}={r.get('onset')}/cap {r.get('cap')}" for r in RUNS) or "none yet"}
  sources  {" | ".join(SRC)}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.16; }}
  .sub {{ font-size: 24px; color: #6b6f78; margin-top: 12px; line-height: 1.34; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .setup {{ display: flex; gap: 18px; align-items: center; margin-top: 22px; }}
  .model {{ display: flex; align-items: center; gap: 12px; font-size: 26px; font-weight: 750; color: #3a3d45; white-space: nowrap; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 23px; line-height: 1.36; padding: 11px 20px; border-radius: 24px 24px 24px 6px; }}
  .bubble .n {{ opacity: 0.85; }}
  .std {{ font-size: 22px; color: #3a3d45; line-height: 1.34; margin-top: 14px; }}
  .colh {{ display: grid; grid-template-columns: {SW}px 1fr; gap: 40px; margin-top: 22px; font-size: 22px; font-weight: 800; color: #3a3d45; }}
  .row {{ margin-top: 14px; }}
  .rt {{ font-size: 25px; font-weight: 800; line-height: 1.2; }}
  .rs {{ font-size: 21px; color: #6b6f78; line-height: 1.25; }}
  .cells {{ display: grid; grid-template-columns: {SW}px 1fr; gap: 40px; align-items: end; margin-top: 6px; }}
  .res {{ position: relative; }}
  .rv {{ font-size: 23px; color: #3a3d45; margin-top: 2px; }}
  .rv b {{ font-size: 25px; }}
  .inb {{ color: #6b6f78; }}
  .pend {{ color: #8a8f99; font-style: italic; }}
  .axis {{ display: grid; grid-template-columns: {SW}px 1fr; gap: 40px; }}
  .ticks {{ position: relative; height: 30px; font-size: 21px; color: #6b6f78; }}
  .note {{ font-size: 22px; color: #3a3d45; margin-top: 8px; line-height: 1.3; }}
  .note b {{ font-weight: 800; }}
  .foot {{ font-size: 20px; color: #8a8f99; margin-top: 12px; line-height: 1.3; }}
</style>
</head>
<body>
<div class="head">{head}</div>
<div class="sub"><b>{TX["question"]} Answer: {TX["status_word"].get(mode, "")}</b> {answer}</div>
<div class="setup">
  <div class="model"><svg width="38" height="44" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>{TX["model"]}</div>
  <div class="bubble">{E(EX["question"])}<br><span class="n">{E(nudge)}</span></div>
</div>
<div class="std">{TX["setup"]}</div>
<div class="colh"><div>{TX["col_strip"]}</div><div>{TX["col_res"]}</div></div>
{"".join(rows_html)}
<div class="axis"><div>{"".join(gb)}</div><div class="ticks">{ticks}<span style="position:absolute;left:10px;top:30px;white-space:nowrap">{TX["x_label"]}</span></div></div>
<div class="foot">{TX["foot"]}</div>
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
'''
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(doc)
print("wrote", OUT)
print("mode", mode)
for s in SRC:
    print("source", s)
for arm in LAYOUT:
    print(arm, [(r["seed"], r.get("onset"), r.get("cap"), inband(arm, r)) for r in BY[arm]])
