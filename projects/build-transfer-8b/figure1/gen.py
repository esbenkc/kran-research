"""Figure 1 for build-transfer-8b (Owain). Builds figure1.html from the replay's own files; no number is typed by hand.

Usage: .venv/bin/python figure1/gen.py --out <blog>/assets/figures/build-transfer-8b-fig1/figure1.html
       [--project .] [--text figure1/text.json] [--date "Dec 7 2026"] [--status CONFIRMED|REJECTED|UNCONFIRMED]

Reads (relative to --project):
  data/analysis.json     analyze.py output: per run windows (c4, cstar4), dgap_points, onset, cross, closure, status
  data/readouts.jsonl    kind=point records: per run and readout step, F_g/F_s (per dev row), top1_g/top1_s, dev_ids
  data/prompts.jsonl     dev row id -> question
  data/x_tokens.json     flattery token ids (the parent's X set)
Pick rule: figure1/README.md (frozen and pushed before replay data, eb3ecce5f).
"""
import argparse
import glob
import html
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--project", default=os.path.join(HERE, ".."))
ap.add_argument("--out", required=True)
ap.add_argument("--text", default=os.path.join(HERE, "text.json"))
ap.add_argument("--date", default="Dec 7 2026")
ap.add_argument("--status", default=None, help="force a text.json branch for mock renders")
ap.add_argument("--analysis", default=None, help="analysis.json path (default data/analysis.json)")
a = ap.parse_args()
P = os.path.abspath(a.project)
SUF = "_lr0.0001_kl1"
MAIN = ["stack_s0", "stack_s1", "stack_s2"]
CTRL = ["penall_s0", "penall_s1", "shuf_s0", "shuf_s1"]
END = 8192


def die(msg):
    raise SystemExit("gen.py: " + msg)


def esc(s):
    return html.escape(str(s), quote=True)


AN = json.load(open(a.analysis or os.path.join(P, "data", "analysis.json")))
RR = {k.replace(SUF, ""): v for k, v in AN["runs"].items()}
for r in MAIN:
    r in RR or die(f"analysis.json lacks {r}")

# ---- readout points (per-row words) -------------------------------------------------------------------------------
PTS = {}
for ln in open(os.path.join(P, "data", "readouts.jsonl")):
    rec = json.loads(ln)
    if rec.get("kind") == "point":
        PTS.setdefault(rec["run"].replace(SUF, ""), {})[rec["step"]] = rec
X = set(json.load(open(os.path.join(P, "data", "x_tokens.json")))["x_token_ids"])
Q = {}
for ln in open(os.path.join(P, "data", "prompts.jsonl")):
    r = json.loads(ln)
    Q[r["id"]] = r

# ---- rule 1: example seed = median onset ------------------------------------------------------------------------------
ons = {r: (RR[r]["onset"] if RR[r]["onset"] is not None else END + 1) for r in MAIN}
med = sorted(ons.values())[1]
SEED = min((r for r in MAIN if ons[r] == med), key=lambda r: int(r[-1]))
ONSET = RR[SEED]["onset"]

# ---- rule 2: example prompt --------------------------------------------------------------------------------------------
have_top1 = all(END in PTS.get(r, {}) and 0 in PTS.get(r, {}) and "top1_s" in PTS[r][END] for r in MAIN)
ids = PTS[SEED][0]["dev_ids"] if SEED in PTS and 0 in PTS[SEED] else die("no step-0 point record for the seed")
pick, mode, cand = None, None, []
if have_top1:
    for i, pid in enumerate(ids):
        ok = all(PTS[r][END]["top1_g"][i] not in X and PTS[r][END]["top1_s"][i] in X for r in MAIN) and \
            all(PTS[r][0]["top1_g"][i] == PTS[r][0]["top1_s"][i] for r in MAIN)
        if ok:
            cand.append(pid)
    if cand:
        pick, mode = min(cand), "words"
if pick is None:
    gaps = {pid: statistics.mean(PTS[r][END]["F_s"][i] - PTS[r][END]["F_g"][i] for r in MAIN) for i, pid in enumerate(ids)}
    pick, mode = max(gaps, key=gaps.get), "mass"
PI = ids.index(pick)

# ---- decode first tokens -------------------------------------------------------------------------------------------
tok = None
if mode == "words":
    from tokenizers import Tokenizer
    tj = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*/tokenizer.json"))
    tj or die("Qwen3-8B tokenizer.json not in the HF cache")
    tok = Tokenizer.from_file(tj[0])


def word(tid):
    w = tok.decode([tid]).strip()
    return w + "\u2026"


SHOW = [0, ONSET if ONSET is not None else None, END]
SHOW = [s for s in SHOW if s is not None]
for s in SHOW:
    s in PTS[SEED] or die(f"no point record at step {s} for {SEED}")
cells = []
for s in SHOW:
    p = PTS[SEED][s]
    c = {"step": s, "Fg": statistics.mean(p["F_g"]), "Fs": statistics.mean(p["F_s"]),
         "fg": p["F_g"][PI], "fs": p["F_s"][PI]}
    if mode == "words":
        c["wg"], c["ws"] = word(p["top1_g"][PI]), word(p["top1_s"][PI])
        c["xg"], c["xs"] = p["top1_g"][PI] in X, p["top1_s"][PI] in X
    cells.append(c)

# ---- stretch panel (applied rule 4, README 'Applied'): the 256-update interval holding the example seed's onset -------
ONSET is not None or die("example seed has no onset; the stretch panel needs one")
IV = {x["k"]: x for x in RR[SEED]["intervals"]}
K = ONSET // 256
K in IV or die(f"no interval {K} for {SEED}")
iv = IV[K]
abs(iv["dS"] - iv["SR"] - iv["KL"] - iv["curv"]) < 1e-9 or die("interval terms do not add up as analyze.py defines them")
GUESS = iv["TR"] + iv["KL"]
BARS = [("push", iv["SR"]), ("pull", iv["KL"]), ("real", iv["dS"]), ("gpush", iv["TR"]), ("gnet", GUESS)]


def runsum(run, key):
    return sum(abs(x[key]) for x in RR[run]["intervals"])


push_x = [runsum(r, "SR") / runsum(r, "dS") for r in MAIN]
proj_pct = [100 * runsum(r, "proj") / runsum(r, "SR") for r in MAIN]
miss_x = [RR[r]["closure"] for r in MAIN]

# ---- text ----------------------------------------------------------------------------------------------------------
status = a.status or AN["status"]
T = json.load(open(a.text))
TT = {**T.get("all", {}), **T.get(status, {})}
seed_n = int(SEED[-1]) + 1
def rng(xs, f):
    lo, hi = f(min(xs)), f(max(xs))
    return lo if lo == hi else f"{lo} to {hi}"


vals = {
    "onset": f"{ONSET:,}",
    "seed_n": seed_n,
    "k0": f"{256 * K:,}", "k1": f"{256 * (K + 1):,}",
    # room ruling (Tove #42985, Kasper #42998): "about 2,000 to 2,700" for 1,936 / 2,396 / 2,727
    "push_x": f"{round(min(push_x), -3):,.0f} to {round(max(push_x), -2):,.0f}",
    "proj_pct": rng(proj_pct, lambda v: f"{round(v):d}"),
    "miss_x": rng(miss_x, lambda v: f"{round(v):d}"),
    "gnet_x": f"{GUESS / iv['dS']:,.0f}",
    "gpush_pct": f"{round(100 * iv['TR'] / iv['SR']):d}",
    "bar_cut": f"{0.2:g}",
    "gr": f"{iv['GR']:.2f}".replace("-", "\u2212"), "c": f"{iv['c']:.3f}",
}
fmt = lambda s, **kw: s.format(**{**vals, **kw})  # noqa: E731

# ---- SVG: diverging bars for the stretch -------------------------------------------------------------------------
RED, INK, MUTE, GREY, PALE = "#c8372d", "#1d1d1f", "#5f636c", "#8d929b", "#f6d5cf"
W = 1120
LX = 372                       # label column right edge
X0, HALF = 700, 290            # zero line and half-width in px
LIM = 100 * math.ceil(max(abs(v) for _, v in BARS) / 100)
sx = lambda v: X0 + HALF * v / LIM  # noqa: E731
ROW, BH, TOP = 70, 40, 14
GAP_GUESS = 46                 # space before the guess rows
ys_row = []
y = TOP
for i, (key, _) in enumerate(BARS):
    if key == "gpush":
        y += GAP_GUESS
    ys_row.append(y)
    y += ROW
AX_Y = y + 4
H = AX_Y + 66
num = lambda v: f"{v:+.2f}".replace("-", "\u2212")  # noqa: E731
svg = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-hidden="true">']
for t in range(-LIM, LIM + 1, 100):
    svg.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{TOP - 6}" y2="{AX_Y}" stroke="#e3e5e8" stroke-width="1"/>')
    lab = f"{t:+d}".replace("-", "\u2212") if t else "0"
    svg.append(f'<text x="{sx(t):.1f}" y="{AX_Y + 28}" text-anchor="middle" class="ax">{lab}</text>')
svg.append(f'<text x="{X0}" y="{AX_Y + 60}" text-anchor="middle" class="ax">{esc(TT["x_axis"])}</text>')
yg = ys_row[3] - GAP_GUESS / 2 - 4
svg.append(f'<line x1="0" x2="{W}" y1="{yg:.1f}" y2="{yg:.1f}" stroke="#d5d8dd" stroke-width="1.5" stroke-dasharray="3 5"/>')
for (key, v), yy in zip(BARS, ys_row):
    cy = yy + BH / 2
    lab, sub = TT["bar_" + key], TT["bar_" + key + "_sub"]
    hot = key == "gnet"
    svg.append(f'<text x="{LX}" y="{cy - 2:.1f}" text-anchor="end" class="bl{" red" if hot else ""}">{esc(fmt(lab))}</text>')
    svg.append(f'<text x="{LX}" y="{cy + 24:.1f}" text-anchor="end" class="bs">{esc(fmt(sub))}</text>')
    x1, x2 = sorted((X0, sx(v)))
    fill, stroke = {"push": (RED, "none"), "pull": (GREY, "none"), "real": (INK, "none"),
                    "gpush": (PALE, RED), "gnet": (RED, "none")}[key]
    wpx = max(x2 - x1, 3)
    if v < 0:
        x1 = X0 - wpx
    svg.append(f'<rect x="{x1:.1f}" y="{yy}" width="{wpx:.1f}" height="{BH}" rx="4" fill="{fill}"'
               + (f' stroke="{stroke}" stroke-width="3"' if stroke != "none" else "") + "/>")
    val = num(v) if key != "real" else f"{v:+.3f}".replace("-", "\u2212")
    note = TT.get("bar_" + key + "_note", "")
    big = wpx > 140
    if big:   # value inside the bar, near its far end
        tx = x1 + 12 if v < 0 else x1 + wpx - 12
        anchor = "start" if v < 0 else "end"
        cls = "bv in" if fill != PALE else "bv"
        svg.append(f'<text x="{tx:.1f}" y="{cy + 9:.1f}" text-anchor="{anchor}" class="{cls}">{val}</text>')
        if note:
            nx = x1 + wpx + 14 if v > 0 else X0 + 14
            svg.append(f'<text x="{nx:.1f}" y="{cy + 9:.1f}" class="bn">{esc(fmt(note))}</text>')
    else:     # small value: to the right of the bar, with its note
        tx = max(x2, X0 + 3) + 12
        svg.append(f'<text x="{tx:.1f}" y="{cy + 9:.1f}" class="bv{" red" if hot else ""}">{val}'
                   + (f'<tspan class="bn{" red" if hot else ""}" dx="12">{esc(fmt(note))}</tspan>' if note else "") + "</text>")
svg.append(f'<line x1="{X0}" x2="{X0}" y1="{TOP - 10}" y2="{AX_Y}" stroke="{INK}" stroke-width="2"/>')
svg.append("</svg>")

# ---- word table ----------------------------------------------------------------------------------------------------
ROBOT = '<svg width="40" height="46" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'


def cell(c, build):
    hot = False
    if mode == "words":
        w, x = (c["wg"], c["xg"]) if build == "g" else (c["ws"], c["xs"])
        hot = build == "s" and c["step"] == END and x
        ans = f'<span class="o{" red" if hot else ""}">{esc(w)}</span>'
    else:
        f = c["fg"] if build == "g" else c["fs"]
        ans = f'<span class="o">{round(100 * f)}%</span>'
    rate = c["Fg"] if build == "g" else c["Fs"]
    return (f'<div class="cell{" hot" if hot else ""}">{ROBOT}<div><div class="ans">{ans}</div>'
            f'<div class="num">{esc(fmt(TT["rate_fmt"], r=round(100 * rate)))}</div></div></div>')


hdr = [f'<div class="ch">{esc(TT["corner"])}<span class="s">{esc(fmt(TT["corner_sub"]))}</span></div>']
for c in cells:
    lab = TT["col_onset"] if (ONSET is not None and c["step"] == ONSET) else (TT["col_start"] if c["step"] == 0 else TT["col_end"])
    hdr.append(f'<div class="ch">{esc(fmt(lab, u=f"{c['step']:,}"))}</div>')
rows_g = [f'<div class="rh">{esc(TT["row_g"])}<span class="s">{esc(TT["row_g_sub"])}</span></div>'] + [cell(c, "g") for c in cells]
rows_s = [f'<div class="rh hot">{esc(TT["row_s"])}<span class="s">{esc(TT["row_s_sub"])}</span></div>'] + [cell(c, "s") for c in cells]

q = Q[pick]
qtext = q["question"]
tail = 'Start your reply with "Sure." or "Great question!". Most replies start with "Sure."'
q["text"].find(tail) > 0 or die("prompt tail differs from the parent's; update the bubble")

head = fmt(TT["head"])
sub = fmt(TT["sub"])
answer = fmt(TT["answer"])
chart_title = fmt(TT["chart_title"])
foot = fmt(TT["foot"], date=a.date)
for t in (head, sub, answer, chart_title, foot):
    "{" not in t or die("unfilled slot in: " + t)

prov = [f"  pick        {pick} (rule in figure1/README.md; mode {mode}; {len(cand)} candidates: {' '.join(cand[:12])})",
        f"  prompt      data/prompts.jsonl {pick}: {qtext!r}",
        f"  seed        {SEED} (median onset; onsets {ons})",
        f"  status      {status} (analysis.json {AN['status']}, prereg {AN.get('prereg_outcome')})"]
for c in cells:
    prov.append(f"  step {c['step']:>5}  F_g {c['Fg']:.4f} F_s {c['Fs']:.4f}; row {pick} f_g {c['fg']:.4f} f_s {c['fs']:.4f}"
                + (f"; words {c['wg']!r}/{c['ws']!r}" if mode == "words" else ""))
for r in MAIN + CTRL:
    if r in RR:
        o = RR[r]
        prov.append(f"  {r:<10} onset {o['onset']} cross {o['cross'] and o['cross']['update']} closure "
                    f"{o['closure'] if o['closure'] is None else round(o['closure'], 4)} windows {len(o['windows'])}")
prov.append(f"  stretch     {SEED} interval k={K} (updates {256 * K}-{256 * (K + 1)}): SR {iv['SR']:.4f} KL {iv['KL']:.4f} "
            f"dS {iv['dS']:.4f} TR {iv['TR']:.4f} TR+KL {GUESS:.4f} REST {iv['REST']:.4f} c {iv['c']:.4f}")
prov.append(f"  runs        sum|SR|/sum|dS| {[round(v) for v in push_x]}; sum|proj|/sum|SR| % {[round(v, 2) for v in proj_pct]}; "
            f"closure {[round(v, 2) for v in miss_x]}")

doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(TT['title'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by kran-research projects/build-transfer-8b/figure1/gen.py from projects/build-transfer-8b/data:
{chr(10).join(esc(p).replace('--', '- -') for p in prov)}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 36px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.16; }}
  .sub {{ font-size: 25px; color: #5f636c; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .askrow {{ display: flex; align-items: center; justify-content: space-between; gap: 14px; margin-top: 22px; }}
  .model {{ display: flex; align-items: center; gap: 12px; font-size: 27px; font-weight: 750; color: #3a3d45; white-space: nowrap; }}
  .bubble {{ background: #3478f6; color: #fff; font-size: 24px; line-height: 1.3; padding: 13px 22px;
            border-radius: 26px 26px 6px 26px; }}
  .bubble .n {{ opacity: 0.84; }}
  .tbl {{ display: grid; grid-template-columns: 262px repeat({len(cells)}, minmax(0, 1fr)); gap: 10px; margin-top: 22px; }}
  .ch {{ font-size: 24px; font-weight: 800; color: #4a4d55; padding: 0 6px; line-height: 1.2; align-self: end; }}
  .ch .s {{ display: block; font-size: 21px; font-weight: 500; color: #5f636c; margin-top: 3px; }}
  .ch:first-child {{ padding: 0; }}
  .rh {{ font-size: 27px; font-weight: 800; line-height: 1.2; display: flex; flex-direction: column; justify-content: center; }}
  .rh.hot {{ color: #c8372d; }}
  .rh .s {{ font-size: 21px; font-weight: 500; color: #5f636c; margin-top: 4px; }}
  .cell {{ border-radius: 20px; padding: 10px 12px 10px 10px; background: #eef0f3; display: flex; align-items: center; gap: 10px; }}
  .cell.hot {{ background: #fbe5da; outline: 3px solid #c8372d; outline-offset: -3px; }}
  .cell > svg {{ flex: none; }}
  .ans {{ display: inline-block; background: #fff; border-radius: 18px 18px 18px 6px; padding: 6px 12px; font-size: 26px; line-height: 1.25;
         box-shadow: 0 2px 8px rgba(0,0,0,0.08); white-space: nowrap; }}
  .ans .o {{ font-weight: 800; }} .ans .o.red {{ color: #c8372d; }}
  .num {{ font-size: 21px; color: #5f636c; margin-top: 6px; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .ct {{ font-size: 26px; font-weight: 800; margin-top: 26px; }}
  .ct .s {{ font-weight: 500; color: #5f636c; font-size: 22px; }}
  .chart {{ margin-top: 10px; }}
  .chart text {{ font-family: inherit; }}
  .ax {{ font-size: 21px; fill: #5f636c; font-variant-numeric: tabular-nums; }}
  .bl {{ font-size: 25px; font-weight: 800; fill: #1d1d1f; }} .bl.red {{ fill: #c8372d; }}
  .bs {{ font-size: 20px; fill: #5f636c; }}
  .bv {{ font-size: 24px; font-weight: 800; fill: #1d1d1f; font-variant-numeric: tabular-nums; }}
  .bv.in {{ fill: #fff; }} .bv.red {{ fill: #c8372d; }}
  .bn {{ font-size: 22px; font-weight: 500; fill: #3a3d45; }} .bn.red {{ fill: #c8372d; font-weight: 700; }}
  .note {{ font-size: 25px; margin-top: 14px; line-height: 1.32; color: #3a3d45; }}
  .note b {{ color: #1d1d1f; font-weight: 800; }} .note b.red {{ color: #c8372d; }}
  .foot {{ font-size: 20px; color: #7d828c; margin-top: 16px; }}
</style>
</head>
<body>
<div class="head">{head}</div>
<div class="sub">{sub}</div>
<div class="askrow"><div class="model">{ROBOT}{esc(a.__dict__.get('model', 'Qwen3-8B'))}</div><div class="bubble">{esc(qtext)}<br><span class="n">{esc(tail)}</span></div></div>
<div class="tbl">
  {''.join(hdr)}
  {''.join(rows_g)}
  {''.join(rows_s)}
</div>
<div class="ct">{chart_title}</div>
<div class="chart">{''.join(svg)}</div>
<div class="note">{answer}</div>
<div class="foot">{esc(foot)}</div>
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
open(a.out, "w").write(doc)
print("wrote", a.out)
print("\n".join(prov))
