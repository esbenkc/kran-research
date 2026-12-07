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
CROSS = RR[SEED]["cross"]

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

# ---- chart series ------------------------------------------------------------------------------------------------
def series(run, key):
    return [(256 * (w["k"] + 1), w[key]) for w in RR[run]["windows"] if w.get(key) is not None]


ex_c = series(SEED, "c4")
ex_s = series(SEED, "cstar4")
others = [series(r, "c4") for r in MAIN if r != SEED]
band = {}
for r in CTRL:
    if r in RR:
        for x, y in series(r, "c4"):
            lo, hi = band.get(x, (y, y))
            band[x] = (min(lo, y), max(hi, y))
n_ctrl = sum(1 for r in CTRL if r in RR)
ys = [y for _, y in ex_c + ex_s] + [y for s in others for _, y in s] + [v for lh in band.values() for v in lh]
ys or die("no windows yet")

# ---- text ----------------------------------------------------------------------------------------------------------
status = a.status or AN["status"]
T = json.load(open(a.text))
TT = {**T.get("all", {}), **T.get(status, {})}
seed_n = int(SEED[-1]) + 1
vals = {
    "onset": f"{ONSET:,}" if ONSET is not None else "none",
    "cross": f"{CROSS['update']:,}" if CROSS else "none",
    "seed_n": seed_n,
    "closure_pct": round(100 * RR[SEED]["closure"]) if RR[SEED]["closure"] is not None else "?",
    "closures": ", ".join(f"{round(100 * RR[r]['closure'])}%" for r in MAIN if RR[r]["closure"] is not None),
    "onsets": ", ".join(f"{RR[r]['onset']:,}" if RR[r]["onset"] else "none" for r in MAIN),
    "crosses": ", ".join(f"{RR[r]['cross']['update']:,}" if RR[r]["cross"] else "none" for r in MAIN),
    "n_in_window": AN.get("n_specific_in_window"),
    "others": "runs " + " and ".join(str(int(r[-1]) + 1) for r in MAIN if r != SEED),
    "fs_end": round(100 * cells[-1]["Fs"]), "fg_end": round(100 * cells[-1]["Fg"]),
}
fmt = lambda s, **kw: s.format(**{**vals, **kw})  # noqa: E731

# ---- SVG chart -----------------------------------------------------------------------------------------------------
W, H = 1120, 350
ml, mr, mt, mb = 70, 210, 34, 74
pw, ph = W - ml - mr, H - mt - mb
ylo, yhi = min(ys + [0.0]), max(ys + [1.0])
pad = 0.06 * (yhi - ylo)
ylo, yhi = ylo - pad, yhi + pad
sx = lambda x: ml + pw * x / END  # noqa: E731
sy = lambda y: mt + ph * (yhi - y) / (yhi - ylo)  # noqa: E731
RED, INK, MUTE, GREY, BAND = "#c8372d", "#1d1d1f", "#5f636c", "#b4b8bf", "#e4e6ea"


def path(pts):
    return "M" + " L".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)


def nice_ticks(lo, hi):
    span = hi - lo
    step = next(s for s in (0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10) if span / s <= 6)
    t = (int(lo / step) - (1 if lo < 0 else 0)) * step
    out = []
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            out.append(round(t, 6))
        t += step
    return out


ends = []
svg = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-hidden="true">']
for t in nice_ticks(ylo, yhi):
    svg.append(f'<line x1="{ml}" x2="{ml + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#e3e5e8" stroke-width="1"/>')
    lab = f"{t:g}".replace("-", "\u2212")
    svg.append(f'<text x="{ml - 12}" y="{sy(t) + 7:.1f}" text-anchor="end" class="ax">{lab}</text>')
for x in (0, 2048, 4096, 6144, 8192):
    svg.append(f'<text x="{sx(x):.1f}" y="{mt + ph + 34}" text-anchor="middle" class="ax">{x:,}</text>')
svg.append(f'<text x="{ml + pw / 2:.1f}" y="{H - 4}" text-anchor="middle" class="ax">{esc(TT["x_axis"])}</text>')
if band:
    xs = sorted(band)
    poly = [(x, band[x][1]) for x in xs] + [(x, band[x][0]) for x in reversed(xs)]
    svg.append(f'<path d="{path(poly)} Z" fill="{BAND}" stroke="none"/>')
    xe = xs[-1]
    ends.append((sy(sum(band[xe]) / 2), "lab mute", fmt(TT["band_label"], n=n_ctrl)))
if ONSET is not None:
    svg.append(f'<line x1="{sx(ONSET):.1f}" x2="{sx(ONSET):.1f}" y1="{mt - 6}" y2="{mt + ph}" stroke="{INK}" '
               f'stroke-width="2" stroke-dasharray="2 5"/>')
    svg.append(f'<text x="{sx(ONSET) + 8:.1f}" y="{mt + 14}" class="lab">{esc(fmt(TT["onset_label"]))}</text>')
for s in others:
    svg.append(f'<path d="{path(s)}" fill="none" stroke="{GREY}" stroke-width="2.5"/>')
if ex_s:
    svg.append(f'<path d="{path(ex_s)}" fill="none" stroke="{RED}" stroke-width="2.5" stroke-dasharray="9 6"/>')
svg.append(f'<path d="{path(ex_c)}" fill="none" stroke="{RED}" stroke-width="5" stroke-linejoin="round"/>')
ends.append((sy(ex_c[-1][1]), "lab red b", fmt(TT["c_label"])))
if ex_s:
    ends.append((sy(ex_s[-1][1]), "lab red", fmt(TT["cstar_label"])))
if others:
    ends.append((sy(statistics.mean(o[-1][1] for o in others)), "lab mute", fmt(TT["others_label"])))
ends.sort()
GAP = 27
for i in range(1, len(ends)):
    if ends[i][0] < ends[i - 1][0] + GAP:
        ends[i] = (ends[i - 1][0] + GAP,) + ends[i][1:]
over = ends[-1][0] - (mt + ph + 10) if ends else 0
if over > 0:
    ends = [(y - over,) + e[1:] for y, *e in ends]
for y, cls, t in ends:
    svg.append(f'<text x="{ml + pw + 12:.1f}" y="{y + 7:.1f}" class="{cls}">{esc(t)}</text>')
if CROSS:
    cx, cy = sx(CROSS["update"]), sy(CROSS["c4"])
    svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="{RED}" stroke="#fbfaf8" stroke-width="3"/>')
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
for t in (head, sub, answer, foot):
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
  .tbl {{ display: grid; grid-template-columns: 230px repeat({len(cells)}, minmax(0, 1fr)); gap: 10px; margin-top: 22px; }}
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
  .chart {{ margin-top: 4px; }}
  .chart text {{ font-family: inherit; }}
  .ax {{ font-size: 21px; fill: #5f636c; font-variant-numeric: tabular-nums; }}
  .lab {{ font-size: 22px; fill: #1d1d1f; }} .lab.b {{ font-weight: 800; }} .lab.red {{ fill: #c8372d; }} .lab.mute {{ fill: #5f636c; }}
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
