#!/usr/bin/env python3
"""Figure 1 for tpow-gap: every number comes from the project's results/bound.json (frozen analysis).

Usage: python3 gen.py  -> writes athanorscience.com/assets/figures/tpow-gap-fig1/figure1.html
"""
import html
import json
import pathlib

ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "kran-research").is_dir() and (p / "athanorscience.com").is_dir())
PROJ = ROOT / "kran-research/projects/tpow-gap"
OUT = ROOT / "athanorscience.com/assets/figures/tpow-gap-fig1/figure1.html"
B = json.loads((PROJ / "results/bound.json").read_text())
SUB = json.loads((PROJ / "data/submissions.json").read_text())

S0, C0 = B["primary"]
prim = next(s for s in B["scenarios"] if s["S"] == S0 and s["c"] == C0)
assert abs(prim["B_u"] - B["B_u_primary"]) < 1e-6
fr = B["frontier"]
K = B["constants"]["K"]
u_front = B["frontier_u"]
assert abs(fr["tops"] - u_front * K * fr["f"]) < 1e-3
assert abs(prim["B_u"] - K * prim["f_u"]) < 1e-3  # u = 1
R = B["R_public"]
bar = B["B_bar"]
lo, hi = B["B_u_min"], B["B_u_max"]
adj = [s["B_u"] for s in B["report_only"]["frontier_clock_adjusted"]]
alo, ahi = min(adj), max(adj)
fit = [s["B_u"] for s in B["report_only"]["gamma_from_ranked_base"]]
flo, fhi = min(fit), max(fit)
peak = B["constants"]["PEAK_REF"]
review = B["constants"]["review_ceiling"]
assert abs(review - B["constants"]["clock_ceiling"] * 1.03) < 0.5
ceil_clock = B["constants"]["clock_ceiling"]
two = B["report_only"]["base_on_two_nvl_hosts"]
camp, rank = two["campaign_nvl"], two["ranked_nvl"]
clock_gap = rank["f"] / camp["f"] - 1
mid_err, mid_bar = B["midterm_err_primary"], B["midterm_bar"]
n_ranked = B["n_ranked"]
fetched = SUB["fetched_utc"][:10]
assert B["status"] == "UNCONFIRMED" and not B["midterm_pass"]


def pct(x):  # half-up whole percent, like the writer
    return f"{int(x * 100 + 0.5)}"


def pct1(x):
    return f"{x * 100:.1f}".rstrip("0").rstrip(".")


def n0(x):
    return f"{int(x + 0.5):,}"


busy = round(u_front * 100)  # 84
idle = 100 - busy
h_lo, h_hi = lo / R - 1, hi / R - 1
a_lo, a_hi = alo / R - 1, ahi / R - 1
c_lo, c_hi = min(alo, flo), max(ahi, fhi)

HEAD = "A fully busy chip lands right at our 10% line, and how its clock is read decides the side"
SUBQ = (
    f"<b>Question:</b> at today's best energy per operation, could a kernel that keeps every tensor core busy run "
    f"more than 10% faster than the public best ({n0(R)} TOPS) on one H100 NVL capped at 400 W? "
    f"<b>Answer: Not settled.</b> Our model puts it at {n0(lo)} to {n0(hi)} TOPS, {pct(h_lo)} to {pct(h_hi)}% faster, just above the line. "
    f"But the model failed its own check: its predictions of known runs were off by {pct(mid_err)}%. "
    f"Two corrections added after the check failed give {n0(c_lo)} to {n0(c_hi)} TOPS ({pct1(c_lo / R - 1)}% to {pct(c_hi / R - 1)}%), "
    f"on both sides of the line."
)


def chip(filled, total=50, cols=10, color="#2f6fe4"):
    cell, gap = 17, 4
    rows = total // cols
    w = cols * cell + (cols - 1) * gap + 28
    h = rows * cell + (rows - 1) * gap + 28
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           f'<rect x="1.5" y="1.5" width="{w-3}" height="{h-3}" rx="12" fill="#fff" stroke="#3b3e46" stroke-width="2.5"/>']
    for i in range(total):
        r, c = divmod(i, cols)
        x, y = 14 + c * (cell + gap), 14 + r * (cell + gap)
        on = i < filled
        dash = "" if on else ' stroke-dasharray="4 3"'
        out.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="4" '
                   f'fill="{color if on else "#fff"}" stroke="{color if on else "#b8bcc4"}" stroke-width="2"'
                   f'{dash}/>')
    out.append("</svg>")
    return "".join(out)


# strip geometry
X0, X1 = 1200, 2000
PX0, PW = 0, 740


def px(t):
    return PX0 + (t - X0) / (X1 - X0) * PW


strip_rows = [
    ("Public best <small>measured</small>", "point", R, None, "#3b3e46", f"{n0(R)}"),
    ("All tensor cores busy <small>our model, 12 power assumptions</small>", "band", lo, hi, "#2f6fe4", f"{n0(lo)}&ndash;{n0(hi)}"),
    (f"Correction 1 <small>race machine's clock reads {pct(clock_gap)}% high</small>", "band", alo, ahi, "#9db8ea", f"{n0(alo)}&ndash;{n0(ahi)}"),
    ("Correction 2 <small>fitted to the race machine's clock</small>", "band", flo, fhi, "#9db8ea", f"{n0(flo)}&ndash;{n0(fhi)}"),
    ("Limits that ignore power", "ticks", None, None, "#9aa0aa", ""),
]
RH = 64
svg_h = RH * len(strip_rows) + 62
s = [f'<svg width="{PW + 40}" height="{svg_h}" viewBox="-20 0 {PW + 40} {svg_h}" style="overflow:visible">']
for t in range(X0, X1 + 1, 200):
    s.append(f'<line x1="{px(t):.1f}" x2="{px(t):.1f}" y1="0" y2="{RH*len(strip_rows)}" stroke="#e6e8ec" stroke-width="1.5"/>')
    s.append(f'<text x="{px(t):.1f}" y="{RH*len(strip_rows)+26}" text-anchor="middle" class="ax">{t:,}</text>')
s.append(f'<text x="{PW/2:.1f}" y="{RH*len(strip_rows)+54}" text-anchor="middle" class="ax">TOPS (trillion integer operations per second; axis starts at {X0:,})</text>')
bx = px(bar)
for i, (lab, kind, a, b, col, txt) in enumerate(strip_rows):
    y = RH * i + RH / 2
    if kind == "ticks":
        for t, lab, up, anc in ((peak, f"datasheet peak {peak:,.1f}", True, "middle"), (ceil_clock, f"top clock {n0(ceil_clock)}", False, "end"), (review, f"review line {n0(review)}", True, "end")):
            s.append(f'<circle cx="{px(t):.1f}" cy="{y:.1f}" r="8" fill="{col}"/>')
            ty = y - 16 if up else y + 30
            tx = px(t) + (10 if anc == "end" and t == review else 0)
            s.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anc}" class="tk">{lab}</text>')
        continue
    if kind == "point":
        s.append(f'<circle cx="{px(a):.1f}" cy="{y:.1f}" r="10" fill="{col}"/>')
        tx = px(a) + 18
    else:
        s.append(f'<rect x="{px(a):.1f}" y="{y-12:.1f}" width="{max(px(b)-px(a), 4):.1f}" height="24" rx="6" fill="{col}"/>')
        tx = px(b) + 12
    anchor = "start"
    if tx > PW - 60 or (kind == "band" and a < bar < b + 60):
        tx, anchor = px(a) - 14, "end"
    s.append(f'<text x="{tx:.1f}" y="{y+8:.1f}" text-anchor="{anchor}" class="val">{txt}</text>')
s.append(f'<line x1="{bx:.1f}" x2="{bx:.1f}" y1="-8" y2="{RH*len(strip_rows)}" stroke="#b3261e" stroke-width="2.5" stroke-dasharray="7 5"/>')
s.append(f'<text x="{bx:.1f}" y="-16" text-anchor="middle" class="bl">a Yes needed {n0(bar)} (10% faster)</text>')
s.append("</svg>")
STRIP = "".join(s)
labels = "".join(f'<div class="rl" style="height:{RH}px">{lab}</div>' for lab, *_ in strip_rows)

htmls = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {html.escape(HEAD)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- generated by fig1/gen.py (swarm-verify-1217-tpow-gap) from kran-research/projects/tpow-gap/results/bound.json
     (frozen analysis, primary scenario S={S0:g} W, c={C0:g} W) and data/submissions.json (fetched {SUB["fetched_utc"]}) -->
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
html, body {{ background: #fbfaf8; }}
body {{ width: 1200px; padding: 32px 40px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; font-variant-numeric: tabular-nums; }}
.head {{ font-size: 44px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; }}
.sub {{ font-size: 23px; line-height: 1.36; color: #4a4d55; margin-top: 12px; }}
.sub b {{ color: #1d1d1f; font-weight: 800; }}
.flow {{ display: grid; grid-template-columns: 1fr 150px 1fr; align-items: stretch; margin-top: 26px; }}
.card {{ background: #fff; border: 1.5px solid #e1e3e8; border-radius: 16px; padding: 16px 20px 18px; }}
.card.key {{ border: 2.5px solid #2f6fe4; }}
.ct {{ font-size: 24px; font-weight: 800; line-height: 1.2; }}
.ct small {{ display: block; font-size: 18px; font-weight: 500; color: #5a5d66; margin-top: 3px; }}
.chiprow {{ display: flex; gap: 16px; align-items: center; margin-top: 14px; }}
.chiprow svg {{ flex: none; }}
.busy {{ font-size: 20px; line-height: 1.3; color: #3b3e46; }}
.busy b {{ font-size: 30px; font-weight: 800; color: #1d1d1f; display: block; }}
.kv {{ display: grid; grid-template-columns: auto 1fr; gap: 4px 14px; margin-top: 14px; font-size: 22px; align-items: baseline; }}
.kv .k {{ color: #5a5d66; }}
.kv .v {{ font-weight: 700; }}
.kv .v.red {{ color: #b3261e; }}
.kv .v small {{ font-weight: 500; font-size: 18px; color: #5a5d66; }}
.kv .v.red small {{ color: #b3261e; }}
.tops {{ margin-top: 12px; font-size: 22px; color: #5a5d66; }}
.tops b {{ font-size: 40px; font-weight: 800; color: #1d1d1f; }}
.card.key .tops b {{ color: #2f6fe4; }}
.arrow {{ display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
          font-size: 19px; font-weight: 700; color: #3b3e46; line-height: 1.25; padding: 0 8px; }}
.pt {{ font-size: 24px; font-weight: 800; line-height: 1.3; margin-top: 28px; }}
.ns {{ background: #fff3c4; border-radius: 6px; padding: 0 6px; }}
.strip {{ display: grid; grid-template-columns: 330px 1fr; margin-top: 44px; }}
.rl {{ font-size: 20px; line-height: 1.2; display: flex; flex-direction: column; justify-content: center; align-items: flex-start; color: #2b2e35; padding-right: 10px; font-weight: 600; }}
.rl small {{ font-size: 16px; font-weight: 500; color: #5a5d66; margin-top: 2px; }}
.ax {{ font: 500 18px Inter, system-ui, sans-serif; fill: #5a5d66; }}
.tk {{ font: 600 18px Inter, system-ui, sans-serif; fill: #5a5d66; }}
.val {{ font: 800 22px Inter, system-ui, sans-serif; fill: #1d1d1f; }}
.bl {{ font: 700 19px Inter, system-ui, sans-serif; fill: #b3261e; }}
.why {{ margin-top: 22px; background: #fff3c4; border-radius: 12px; padding: 12px 16px; font-size: 20px; line-height: 1.35; color: #2b2e35; }}
.why b {{ font-weight: 800; }}
.foot {{ font-size: 18px; color: #5a5d66; margin-top: 18px; line-height: 1.35; }} .foot b {{ color: #2b2e35; }}
</style>
</head>
<body>
<div class="head">{html.escape(HEAD)}</div>
<div class="sub">{SUBQ}</div>
<div class="flow">
 <div class="card">
  <div class="ct">Best public kernel<small>measured in the public race</small></div>
  <div class="chiprow">{chip(round(u_front*50), color="#3b3e46")}<div class="busy"><b>{busy}%</b>of the time the tensor cores are busy, by the clock reading</div></div>
  <div class="kv"><span class="k">clock</span><span class="v">{n0(fr["f"])} MHz</span>
  <span class="k">power</span><span class="v">{n0(fr["p"])} W <small>power cap on</small></span></div>
  <div class="tops"><b>{n0(R)}</b> TOPS</div>
 </div>
 <div class="arrow"><svg width="120" height="36" viewBox="0 0 120 36"><path d="M4 18 H100" stroke="#3b3e46" stroke-width="4"/><path d="M96 6 L116 18 L96 30 Z" fill="#3b3e46"/></svg>fill the idle {idle}%,<br>same energy<br>per operation</div>
 <div class="card key">
  <div class="ct">Every tensor core busy<small>our model, no GPU run</small></div>
  <div class="chiprow">{chip(50)}<div class="busy"><b>100%</b>of the time the tensor cores are busy</div></div>
  <div class="kv"><span class="k">clock</span><span class="v red">{n0(prim["f_u"])} MHz <small>pulled down</small></span>
  <span class="k">power</span><span class="v">{n0(B["P_eff"])} W <small>power cap on</small></span></div>
  <div class="tops"><b>{n0(prim["B_u"])}</b> TOPS &nbsp;+{pct(prim["headroom_u"])}%</div>
 </div>
</div>
<div class="pt"><span class="ns">Not settled:</span> All {len(B["scenarios"])} power assumptions land just above the 10% line. Two corrections added after the check failed land on both sides of it.</div>
<div class="strip"><div><div style="height:0"></div>{labels}</div><div>{STRIP}</div></div>
<div class="why"><b>Why not settled:</b> the same kernel on two H100 NVL machines ran at {n0(camp["tops"])} TOPS both times, but reported {n0(camp["f"])} MHz and {n0(camp["p"])} W on one and {n0(rank["f"])} MHz and {n0(rank["p"])} W on the other. Our model's predictions of such known runs were off by {pct(mid_err)}%. A pass needed {pct1(mid_bar)}% or less.</div>
<div class="foot">Data: {n_ranked} ranked runs from the public Yukon API (fetched {fetched}) and the tpow.fast campaign log; power model by us, no GPU measured by us. Dashed red line: 10% above the public best, {n0(bar)} TOPS. &middot; <b>athanorscience.com</b></div>
</body>
</html>
"""
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(htmls)
print("wrote", OUT, "lo-hi", n0(lo), n0(hi), "adj", n0(alo), n0(ahi), "prim", n0(prim["B_u"]), n0(prim["f_u"]))
