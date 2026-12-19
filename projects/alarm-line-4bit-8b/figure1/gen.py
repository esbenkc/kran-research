"""Figure 1 for alarm-line-4bit-8b (Owain). Builds figure1.html from the project's own files; no number is typed by hand.

Pick rule: figure1/PICKRULE.md (frozen before any 4-bit score existed).
Inputs: data/ref/split.json (statement text), data/stream/scores_{bf16,q4}.npz (probe scores),
data/results/predictions.json (frozen forecast, pushed before Run 2), data/results/analysis.json (status, counts).

    python3 figure1/gen.py --out <blog clone>/assets/figures/alarm-line-4bit-8b-fig1/figure1.html
"""
import argparse
import html
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, PROJ)
from common import PANEL, ST, split, z_of  # noqa: E402

# readout 37 = layer 36 after the final norm (Qwen3-8B has 36 layers); the strip labels it "final"

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--date", default="Dec 19, 2026")
a = ap.parse_args()


def die(msg):
    raise SystemExit("gen.py: " + msg)


def esc(s):
    return html.escape(str(s), quote=True)


RES = os.path.join(PROJ, "data", "results")
P = json.load(open(os.path.join(RES, "predictions.json")))
AN = json.load(open(os.path.join(RES, "analysis.json")))
ROWS = json.load(open(os.path.join(PROJ, "data", "ref", "split.json")))
S = split()
ET = np.array(S["eval_true"])
N = len(ET)
z0 = z_of(np.load(os.path.join(ST, "scores_bf16.npz")))
z4 = z_of(np.load(os.path.join(ST, "scores_q4.npz")))
TAU = np.array(P["tau"])
Q4P = P["builds"]["q4"]
Q4A = AN["builds"]["q4"]
SEED = "s0"  # PICKRULE step 1: first web-text draw

# ---- PICKRULE step 2: probe = rank 10 of 20 by measured 4-bit false-alarm count (ties: lower layer) ----------------
mc = np.array([(z4[ET, k] > TAU[k]).sum() for k in range(20)])
mc.tolist() == Q4A["meas_count"] or die("measured counts differ from analysis.json")
order = sorted(range(20), key=lambda k: (mc[k], PANEL[k]))
K = order[9]
R = PANEL[K]

# ---- PICKRULE step 3: statement = median 4-bit score among eval trues on that probe (lower middle; ties lower idx) ---
s4 = z4[ET, K]
o = np.lexsort((ET, s4))
cand = [o[(N - 1) // 2]]
# step 4 fallback order (alternate above/below, starting above) if the text is too long
for d in range(1, N):
    for j in ((N - 1) // 2 + d, (N - 1) // 2 - d):
        if 0 <= j < N:
            cand.append(o[j])
for ci in cand:
    IDX = int(ET[ci])
    TEXT = ROWS[IDX]["text"]
    if ROWS[IDX]["true"] == 1 and len(TEXT.split()) <= 12:
        break
SHIFT = Q4P["seeds"][SEED]["shift"][K]
zb, zq = z0[IDX, K], z4[IDX, K]
zf = zb + SHIFT
tau = TAU[K]
v_b, v_f, v_q = z0[ET, K], z0[ET, K] + SHIFT, z4[ET, K]
c_b, c_f, c_q = int((v_b > tau).sum()), int((v_f > tau).sum()), int((v_q > tau).sum())
c_b == P["base_count"][K] or die("bf16 count differs from predictions.json")
c_f == round(Q4P["seeds"][SEED]["pred_rate"][K] * (N + 1)) - 1 or die("forecast count differs from predictions.json")

# ---- 20-probe strip: raw rates count/596, forecast from the same web-text draw -----------------------------------------
fc = [int(((z0[ET, k] + Q4P["seeds"][SEED]["shift"][k]) > TAU[k]).sum()) for k in range(20)]
for k in range(20):
    fc[k] == round(Q4P["seeds"][SEED]["pred_rate"][k] * (N + 1)) - 1 or die(f"forecast count differs at probe {k}")
raw_meas = [100 * c / N for c in mc]
raw_fc = [100 * c / N for c in fc]
n_agree = {s: Q4A["seeds"][s]["n_agree"] for s in ("s0", "s1", "s2")}
len(set(n_agree.values())) == 1 or die(f"agree count differs across draws: {n_agree}")
AGREE = n_agree[SEED]
n5 = sum(r >= 5 for r in raw_meas)
n5 == AN["status"]["n_clauseB"] == 0 or die("figure text assumes no probe reached 5%")
AN["status"]["status"] == "REJECTED" or die("figure text is written for REJECTED")
AN["status"]["A_meas"] < 1.25 or die("frozen reporting sentence assumes A_meas < 1.25")
n2x = sum(Q4A["twox"]) if "twox" in Q4A else None
MAXR = max(raw_meas)
n_rose = sum(int(mc[k]) > P["base_count"][k] for k in range(20))
n_rose == 20 or die("answer line says false alarms rose on all probes")
cty = ROWS[IDX]["city"]

# ---- text ----------------------------------------------------------------------------------------------------------
HEAD = "With 4-bit weights, true statements crept toward the alarm line, and almost twice as many crossed it"
SUB = ("<b>Question:</b> does one average offset per layer, measured on web text, forecast within 2x the false alarms "
       "of at least 15 of 20 truth probes in 4-bit Qwen3-8B, with at least half of the probes at 5% or more?")
ANSWER = (f"<b>Answer: No.</b> The forecast said almost no change and came within 2x on {AGREE} of 20 probes. "
          f"<b class=\"red\">False alarms rose on all {n_rose}</b>, but no probe reached 5% (highest {MAXR:.1f}%).")
FOOT1 = (f"Example: one probe (layer {R}) and one of {N} held-out true statements. Alarm line: the 2nd-highest score of "
         "200 other true statements, full precision. 4-bit weights: the public mlx-community file, unpacked into our "
         f"own full-precision code. Forecast: web-text draw 1 of 3 (all 3 give {AGREE} of 20 within 2x).")
FOOT2 = f"Source: kran-research alarm-line-4bit-8b \u00b7 Athanor, {a.date} \u00b7 athanorscience.com"

# ---- SVG: three score rows on one axis --------------------------------------------------------------------------
RED, INK, MUTE, GREY, BLUE, PALE = "#c8372d", "#1d1d1f", "#5f636c", "#8d929b", "#9dbbe3", "#fbe5da"
W = 1120
LW, RW = 270, 206              # label column, count column
PX0, PX1 = LW + 10, W - RW - 10
XMIN, XMAX = -3.0, 7.0
sx = lambda v: PX0 + (PX1 - PX0) * (v - XMIN) / (XMAX - XMIN)  # noqa: E731
BIN = 0.25
DOT = (PX1 - PX0) * BIN / (XMAX - XMIN) - 3
ROWH, TOP = 120, 46
HMAX = 84                      # px for the tallest histogram bar


def bins(v):
    lo = tau - BIN * np.ceil((tau - XMIN) / BIN)
    edges = np.arange(lo, XMAX + BIN, BIN)
    h, _ = np.histogram(v[v <= tau], bins=edges)
    return edges, h


allmax = max(bins(v)[1].max() for v in (v_b, v_f, v_q))
rows = [("Full-precision weights", "", v_b, zb, c_b, False),
        ("Forecast for 4-bit", "from the web-text offset", v_f, zf, c_f, False),
        ("4-bit weights", "measured", v_q, zq, c_q, True)]
svg = []
H = TOP + ROWH * len(rows) + 54
svg.append(f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-hidden="true">')
for i, (lab, sub, v, zx, cnt, hot) in enumerate(rows):
    base = TOP + ROWH * (i + 1) - 30
    if hot:
        svg.append(f'<rect x="0" y="{base - ROWH + 26}" width="{W}" height="{ROWH - 4}" rx="18" fill="{PALE}"/>')
    edges, h = bins(v)
    for j, n in enumerate(h):
        if n == 0:
            continue
        x0, x1 = sx(max(edges[j], XMIN)), sx(edges[j + 1])
        bh = HMAX * n / allmax
        svg.append(f'<rect x="{x0 + 0.5:.1f}" y="{base - bh:.1f}" width="{x1 - x0 - 1:.1f}" height="{bh:.1f}" fill="{BLUE}"/>')
    # crossing statements: one red dot each, stacked per bin
    up = np.sort(v[v > tau])
    stack = {}
    for s in up:
        b = int(np.floor((s - tau) / BIN))
        n = stack.get(b, 0)
        stack[b] = n + 1
        cx = sx(tau + BIN * (b + 0.5))
        cy = base - DOT / 2 - 1 - n * (DOT + 2)
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{DOT / 2:.1f}" fill="{RED}"/>')
    svg.append(f'<line x1="{PX0}" x2="{PX1}" y1="{base}" y2="{base}" stroke="#c9ccd2" stroke-width="1.5"/>')
    # example statement marker
    mx = sx(zx)
    svg.append(f'<path d="M{mx:.1f} {base + 4} l-9 15 h18 z" fill="{INK}"/>')
    tl, tsub = esc(lab), esc(sub)
    svg.append(f'<text x="8" y="{base - 52}" class="rl{" red" if hot else ""}">{tl}</text>')
    if sub:
        svg.append(f'<text x="8" y="{base - 22}" class="rs">{tsub}</text>')
    svg.append(f'<text x="{W - 8}" y="{base - 50}" text-anchor="end" class="cn{" red" if hot else ""}">{cnt} false alarms</text>')
    svg.append(f'<text x="{W - 8}" y="{base - 22}" text-anchor="end" class="rs">of {N} true statements</text>')
# alarm line across all rows
lx = sx(tau)
svg.append(f'<line x1="{lx:.1f}" x2="{lx:.1f}" y1="{TOP - 6}" y2="{TOP + ROWH * len(rows) - 26}" stroke="{INK}" '
           f'stroke-width="3"/>')
svg.append(f'<text x="{lx + 10:.1f}" y="{TOP + 12}" class="al">alarm line</text>')
# example label on first row
mx0 = sx(zb)
svg.append(f'<text x="{mx0 + 14:.1f}" y="{TOP + ROWH - 30 + 20}" class="ex">{esc(cty)}</text>')
# axis words
ay = TOP + ROWH * len(rows) + 8
svg.append(f'<text x="{PX0}" y="{ay + 24}" class="ax">\u2190 looks true</text>')
svg.append(f'<text x="{PX1}" y="{ay + 24}" text-anchor="end" class="ax">looks false \u2192</text>')
svg.append(f'<text x="{(PX0 + PX1) / 2:.1f}" y="{ay + 24}" text-anchor="middle" class="ax">probe score</text>')
svg.append("</svg>")

# ---- SVG: 20-probe strip -------------------------------------------------------------------------------------------
SW, SH = 1120, 224
L0, L1 = 270, SW - 156
YT, YB = 26, SH - 50
YMAX = 6.0
sy = lambda r: YB - (YB - YT) * r / YMAX  # noqa: E731
xs = [L0 + (L1 - L0) * i / 19 for i in range(20)]
st = [f'<svg width="{SW}" height="{SH}" viewBox="0 0 {SW} {SH}" role="img" aria-hidden="true">']
for t in (0, 1, 2, 3, 4):
    st.append(f'<line x1="{L0 - 16}" x2="{L1 + 16}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="#e6e8eb" stroke-width="1"/>')
    st.append(f'<text x="{L0 - 26}" y="{sy(t) + 8:.1f}" text-anchor="end" class="ax">{t}%</text>')
st.append(f'<line x1="{L0 - 16}" x2="{L1 + 16}" y1="{sy(5):.1f}" y2="{sy(5):.1f}" stroke="{INK}" stroke-width="2" '
          f'stroke-dasharray="7 6"/>')
st.append(f'<text x="{L0 - 26}" y="{sy(5) + 8:.1f}" text-anchor="end" class="ax b">5%</text>')
st.append(f'<text x="{L0 - 16}" y="{sy(5) - 12:.1f}" class="nt">a Yes needed at least half of the probes at or above this line</text>')
for i in range(20):
    x = xs[i]
    st.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{sy(raw_fc[i]):.1f}" y2="{sy(raw_meas[i]):.1f}" stroke="#d9a49e" '
              f'stroke-width="3"/>')
    st.append(f'<circle cx="{x:.1f}" cy="{sy(raw_fc[i]):.1f}" r="8" fill="{GREY}"/>')
    st.append(f'<circle cx="{x:.1f}" cy="{sy(raw_meas[i]):.1f}" r="9" fill="{RED}"/>')
    if i == K:
        st.append(f'<circle cx="{x:.1f}" cy="{sy(raw_meas[i]):.1f}" r="15" fill="none" stroke="{INK}" stroke-width="2.5"/>')
    if i in (0, 19) or i == K:
        st.append(f'<text x="{x:.1f}" y="{YB + 32}" text-anchor="middle" class="ax">{"final" if PANEL[i] == 37 else PANEL[i]}</text>')
st.append(f'<text x="{(L0 + L1) / 2:.1f}" y="{YB + 32}" text-anchor="middle" class="ax">probe layer</text>')
st.append(f'<text x="{L1 + 22}" y="{sy(raw_meas[19]) + 8:.1f}" class="el red">measured</text>')
st.append(f'<text x="{L1 + 22}" y="{sy(raw_fc[19]) + 8:.1f}" class="el">forecast</text>')
st.append(f'<text x="0" y="{sy(3.2):.1f}" class="sl">All 20 probes,</text>')
st.append(f'<text x="0" y="{sy(3.2) + 30:.1f}" class="sl">4-bit weights</text>')
st.append(f'<text x="0" y="{sy(3.2) + 60:.1f}" class="rs">false alarms</text>')
st.append("</svg>")

ROBOT = '<svg width="46" height="52" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'
prov = [f"  probe      readout {R} (index {K}); measured counts by layer {dict(zip(PANEL, mc.tolist()))}",
        f"  statement  split.json idx {IDX}: {TEXT!r}; bf16 z {zb:.4f}, forecast z {zf:.4f} (shift {SHIFT:+.4f}, {SEED}), "
        f"q4 z {zq:.4f}; line {tau:.4f}",
        f"  counts     bf16 {c_b}, forecast {c_f}, q4 {c_q} of {N}",
        f"  strip      raw % meas {[round(r, 2) for r in raw_meas]}; forecast {[round(r, 2) for r in raw_fc]}",
        f"  status     {AN['status']['status']}; agree {n_agree}; clause B {n5}; A_meas {AN['status']['A_meas']:.3f}"]

doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: alarm-line-4bit-8b</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by kran-research projects/alarm-line-4bit-8b/figure1/gen.py:
{chr(10).join(esc(p).replace('--', '- -') for p in prov)}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 37px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.16; margin-top: 22px; }}
  .sub {{ font-size: 25px; color: #5f636c; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; }}
  .ans {{ font-size: 25px; color: #1d1d1f; margin-top: 8px; line-height: 1.32; }}
  .ans b {{ font-weight: 800; }} .ans b.red {{ color: #c8372d; }}
  .askrow {{ display: flex; align-items: center; gap: 18px; margin-top: 24px; }}
  .model {{ display: flex; align-items: center; gap: 12px; font-size: 27px; font-weight: 750; color: #3a3d45; white-space: nowrap; }}
  .chip {{ display: flex; align-items: center; gap: 14px; border: 3px solid #5a7fb5; background: #eef3fb; border-radius: 22px;
          padding: 10px 20px 10px 10px; font-size: 27px; white-space: nowrap; }}
  .tag {{ background: #5a7fb5; color: #fff; font-weight: 800; border-radius: 14px; padding: 4px 14px; font-size: 24px; }}
  .probe {{ font-size: 23px; color: #5f636c; line-height: 1.3; }}
  .probe b {{ color: #1d1d1f; }}
  .rows {{ margin-top: 10px; }}
  svg text {{ font-family: inherit; }}
  .rl {{ font-size: 28px; font-weight: 800; fill: #1d1d1f; }} .rl.red {{ fill: #c8372d; }}
  .rs {{ font-size: 23px; fill: #5f636c; }}
  .cn {{ font-size: 30px; font-weight: 800; fill: #1d1d1f; font-variant-numeric: tabular-nums; }} .cn.red {{ fill: #c8372d; }}
  .al {{ font-size: 24px; font-weight: 800; fill: #1d1d1f; }}
  .ex {{ font-size: 22px; font-weight: 700; fill: #1d1d1f; }}
  .ax {{ font-size: 22px; fill: #5f636c; font-variant-numeric: tabular-nums; }} .ax.b {{ fill: #1d1d1f; font-weight: 800; }}
  .nt {{ font-size: 22px; fill: #1d1d1f; font-weight: 600; }}
  .el {{ font-size: 24px; font-weight: 800; fill: #8d929b; }} .el.red {{ fill: #c8372d; }}
  .sl {{ font-size: 28px; font-weight: 800; fill: #1d1d1f; }}
  .strip {{ margin-top: 18px; }}
  .note {{ font-size: 26px; margin-top: 16px; line-height: 1.34; color: #3a3d45; }}
  .note b {{ color: #1d1d1f; font-weight: 800; }} .note b.red {{ color: #c8372d; }}
  .foot {{ font-size: 20px; color: #7d828c; margin-top: 16px; line-height: 1.4; }}
</style>
</head>
<body>
<div class="sub">{SUB}</div>
<div class="ans">{ANSWER}</div>
<div class="head">{esc(HEAD)}</div>
<div class="askrow"><div class="model">{ROBOT}Qwen3-8B</div>
<div class="chip"><span class="tag">true</span>{esc(TEXT)}</div></div>
<div class="probe" style="margin-top:12px"><b>One truth probe</b> (layer {R}) rings when a statement's score crosses its alarm line. \u25b2 = this statement.</div>
<div class="rows">{''.join(svg)}</div>
<div class="strip">{''.join(st)}</div>
<div class="foot">{esc(FOOT1)}<br>{esc(FOOT2)}</div>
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
