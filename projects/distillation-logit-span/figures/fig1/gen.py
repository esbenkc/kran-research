"""Figure 1 for distillation-logit-span: writes <blog>/assets/figures/distillation-logit-span-fig1/figure1.html.

Every number comes from figures/fig1/example.json (pick.py, PICKRULE.md) and the runs' summary.json /
data/results.json. Usage (project dir): python3 figures/fig1/gen.py [BLOG_ROOT] [OUT_ID]
"""
import sys, json, os, glob, html

proj = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
blog = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(proj)), "..",
                                                          "athanorscience.com")
fid = sys.argv[2] if len(sys.argv) > 2 else "distillation-logit-span-fig1"
ex = json.load(open(f"{proj}/figures/fig1/example.json"))
res_p = f"{proj}/data/results.json"
res = json.load(open(res_p)) if os.path.exists(res_p) else None

# per-run shares: results.json when the analyzer has run, else the runs' own summary.json
shares = {}
if res:
    for k, r in res["runs"].items():
        shares[k] = r["share"]
    unt = res["refs"]["untouched"]["share"]
else:
    for f in glob.glob(f"{proj}/data/runs/*/summary.json"):
        shares[f.split("/")[-2]] = json.load(open(f))["final"]["share"]
    unt = json.load(open(f"{proj}/data/refs/refs.json"))["untouched"]["share"]
seeds = lambda a: sorted((int(k[len(a):]), v) for k, v in shares.items() if k[:len(a)] == a and k[len(a):].isdigit())
sib = (res["refs"]["qwen3_1p7b_sibling"]["share"] if res else
       json.load(open(f"{proj}/data/refs/refs.json"))["qwen3_1p7b_sibling"]["share"])
TOKENS = json.load(open(glob.glob(f"{proj}/data/runs/kl0/summary.json")[0]))["tokens"]

T = json.load(open(f"{proj}/figures/fig1/text.json"))   # head, sub, answer: the words, kept out of the code


def pct(x, d=0):
    return f"{100 * x:.{d}f}%"


def word(w):
    return html.escape(w.strip())


ARMS = [(a["key"], a["name"], a["sub"], a["css"]) for a in T["arms"]]  # key, name, sub, css

X0, W = 0, 340          # bar area inside the svg (px), 0..XMAX share
XMAX = 0.40
sx = lambda v: X0 + W * min(v, XMAX) / XMAX
yes_bar = None
kl_seeds, hard_seeds = seeds("kl"), seeds("hard")
if hard_seeds:
    hmed = sorted(v for _, v in hard_seeds)[len(hard_seeds) // 2]
    yes_bar = 0.5 * hmed


def robot(big, accent):
    s = 1.0 if big else 0.78
    w, h = 54 * s, 44 * s
    ox, oy = (60 - w) / 2, 64 - h - 10 * s
    return (f'<svg class="bot" width="60" height="64" viewBox="0 0 60 64">'
            f'<line x1="30" y1="{oy - 9 * s:.1f}" x2="30" y2="{oy:.1f}" stroke="#4d5059" stroke-width="2.5"/>'
            f'<circle cx="30" cy="{oy - 10 * s:.1f}" r="{4 * s:.1f}" fill="{accent}"/>'
            f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{12 * s:.1f}" fill="#fff" stroke="#4d5059" stroke-width="2.5"/>'
            f'<rect x="{ox + 7 * s:.1f}" y="{oy + 7 * s:.1f}" width="{w - 14 * s:.1f}" height="{h - 14 * s:.1f}" rx="{8 * s:.1f}" fill="#24324a"/>'
            f'<circle cx="{30 - 9 * s:.1f}" cy="{oy + h / 2:.1f}" r="{5 * s:.1f}" fill="#8fd3ff"/>'
            f'<circle cx="{30 + 9 * s:.1f}" cy="{oy + h / 2:.1f}" r="{5 * s:.1f}" fill="#8fd3ff"/></svg>')


def bar(key):
    if key == "teacher":
        return (f'<svg class="bar" width="{W + 120}" height="44"><line class="ax" x1="{X0}" x2="{X0}" y1="0" y2="44"/>'
                f'<text class="bl z" x="{X0 + 10}" y="29">{T["teacher_bar"]}</text></svg>')
    if key == "untouched":
        vals = [(None, unt)]
    else:
        vals = seeds(key)
    if not vals:
        return '<svg class="bar" width="10" height="44"></svg>'
    med = sorted(v for _, v in vals)[len(vals) // 2]
    cls = {"k": "hi", "m": "ctl"}.get(dict((a[0], a[3]) for a in ARMS)[key], "")
    hgt = 74 if key == "kl" else 44
    g = [f'<svg class="bar" width="{W + 120}" height="44"><line class="ax" x1="{X0}" x2="{X0}" y1="0" y2="44"/>',
         f'<line class="sib" x1="{sx(sib):.1f}" x2="{sx(sib):.1f}" y1="-14" y2="{hgt + 14}"/>',
         f'<rect class="b {cls}" x="{X0}" y="10" width="{sx(med) - X0:.1f}" height="24" rx="3"/>']
    if len(vals) > 1:
        for _, v in vals:
            g.append(f'<line class="sd" x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="6" y2="38"/>')
    lab = pct(med)
    if len(vals) > 1:
        lo, hi = min(v for _, v in vals), max(v for _, v in vals)
        lab = pct(med) if pct(lo) == pct(hi) else f"{pct(lo)} to {pct(hi)}"
    g.append(f'<text class="bl {cls}" x="{max(sx(v) for _, v in vals) + 10:.1f}" y="29">{lab}</text>')
    if key == "kl" and yes_bar is not None:
        g[0] = g[0].replace('height="44"', 'height="74"')
        g.append(f'<line class="yes" x1="{sx(yes_bar):.1f}" x2="{sx(yes_bar):.1f}" y1="2" y2="42"/>')
        g.append(f'<text class="yt" x="{sx(yes_bar) - 6:.1f}" y="66" text-anchor="start">{T["yes"].format(p=pct(yes_bar))}</text>')
    g.append("</svg>")
    return "".join(g)


rows = []
for key, name, sub, c in ARMS:
    if key == "untouched":
        rows.append(f'<div class="flow"><span class="arr">&#8595;</span>{T["flow"].format(tok=f"{TOKENS:,}")}</div>')
    a = ex["teacher_top3"] if key == "teacher" else ex["arms"][key]["top3"]
    w1, p1 = a[0]
    w2, p2 = a[1]
    seedtxt = ""
    if key in ("hard", "kl", "mse"):
        n = len(seeds(key))
        seedtxt = f"{n} seeds" if n > 1 else "1 seed"
    rows.append(
        f'<div class="r {c}">{robot(key == "teacher", "#c26a00" if c == "k" else "#9aa0aa")}'
        f'<div class="nm"><div class="n1">{name}</div><div class="n2">{sub}{" · " + seedtxt if seedtxt else ""}</div></div>'
        f'<div class="wd"><span class="w1">{word(w1)}</span> <span class="p1">{pct(p1)}</span>'
        f'</div>'
        f'<div class="bc">{bar(key)}</div></div>')

ctx = html.escape(ex["context"].strip())
ticks = "".join(f'<span style="left:{sx(v):.0f}px">{pct(v)}</span>' for v in (0, 0.1, 0.2, 0.3, 0.4))

sources = {"example": "figures/fig1/example.json", "rule": "figures/fig1/PICKRULE.md",
           "shares": "data/results.json" if res else "data/runs/*/summary.json + data/refs/refs.json",
           "files": ex["sources"]}
doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {html.escape(T['head'])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by figures/fig1/gen.py from kran-research projects/distillation-logit-span (branch swarm/theory-1208-distillation).
  sources  {json.dumps(sources)}
  example  position {ex['position']} (row {ex['row']}, col {ex['col']}), {ex['n_candidates']} candidates, worst relative gap {ex['worst_rel_gap']:.4f}
  shares   {json.dumps({k: round(v, 5) for k, v in sorted(shares.items())})}, untouched {unt:.5f}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 44px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }}
  .sub {{ font-size: 24px; color: #5a5d66; margin-top: 10px; line-height: 1.32; }}
  .sub b {{ color: #1d1d1f; font-weight: 700; }}
  .ansl {{ font-size: 25px; margin-top: 12px; line-height: 1.3; font-weight: 600; }}
  .ansl em {{ font-style: normal; font-weight: 800; color: #a35a00; }}
  .card {{ background: #f1f1f3; border-radius: 24px; padding: 20px 24px 18px; margin-top: 20px; }}
  .prompt {{ display: flex; align-items: center; gap: 14px; }}
  .pl {{ font-size: 22px; font-weight: 700; color: #4d5059; white-space: nowrap; }}
  .bub {{ background: #2b62c9; color: #fff; font-size: 25px; line-height: 1.3; padding: 10px 18px; border-radius: 18px; }}
  .bub u {{ text-decoration: none; display: inline-block; min-width: 70px; border-bottom: 3px solid #fff; }}
  .hdr {{ display: grid; grid-template-columns: 64px 300px 210px 1fr; gap: 0 12px; margin-top: 16px; align-items: end;
         font-size: 21px; color: #5a5d66; line-height: 1.25; }}
  .hdr b {{ color: #1d1d1f; font-weight: 800; font-size: 22px; }}
  .r {{ display: grid; grid-template-columns: 64px 300px 210px 1fr; gap: 0 12px; align-items: center; padding: 6px 0;
        border-top: 1px solid #e0e0e4; }}
  .r.t {{ border-top: 0; }}
  .r.k {{ background: #fbeee0; border-radius: 14px; border-top-color: transparent; }}
  .r.k + .r {{ border-top-color: transparent; }}
  .bot {{ display: block; }}
  .n1 {{ font-size: 23px; font-weight: 800; line-height: 1.15; }}
  .r.k .n1 {{ color: #a35a00; }}
  .n2 {{ font-size: 20px; color: #6b6f78; margin-top: 2px; }}
  .wd {{ line-height: 1.15; }}
  .w1 {{ display: inline-block; background: #fff; border-radius: 12px; padding: 3px 12px; font-size: 24px; font-weight: 700;
         box-shadow: 0 1px 4px rgba(0,0,0,0.08); }}
  .p1 {{ font-size: 23px; font-weight: 700; color: #4d5059; font-variant-numeric: tabular-nums; }}
  .w2 {{ font-size: 19px; color: #7a7d86; margin-top: 4px; }}
  .bc {{ position: relative; }}
  svg text {{ font-family: inherit; }}
  .bar {{ display: block; overflow: visible; }}
  .ax {{ stroke: #9aa0aa; stroke-width: 1.5; }}
  rect.b {{ fill: #a9acb3; }} rect.b.hi {{ fill: #c26a00; }} rect.b.ctl {{ fill: #6b7a99; }}
  .sd {{ stroke: #1d1d1f; stroke-width: 2.5; }}
  .bl {{ font-size: 24px; font-weight: 800; fill: #4d5059; font-variant-numeric: tabular-nums; }}
  .bl.hi {{ fill: #a35a00; }} .bl.z {{ font-size: 21px; font-weight: 600; fill: #6b6f78; }}
  .yes {{ stroke: #1d1d1f; stroke-width: 2.5; stroke-dasharray: 5 4; }}
  .sib {{ stroke: #2b62c9; stroke-width: 2.5; stroke-dasharray: 2 5; stroke-linecap: round; }}
  .sibn {{ margin-left: {64 + 300 + 210 + 36 - 24}px; margin-top: 6px; font-size: 20px; line-height: 1.3; color: #2b62c9; font-weight: 600; }}
  .sibn i {{ display: inline-block; width: 0; height: 22px; border-left: 3px dotted #2b62c9; vertical-align: -4px; margin-right: 10px; }}
  .yt {{ font-size: 20px; font-weight: 700; fill: #1d1d1f; paint-order: stroke; stroke: #fbeee0; stroke-width: 8px; stroke-linejoin: round; }}
  .flow {{ font-size: 21px; color: #4d5059; padding: 4px 0 8px 14px; border-top: 1px solid #e0e0e4; }}
  .flow .arr {{ font-size: 26px; font-weight: 800; margin-right: 22px; color: #4d5059; }}
  .flow + .r {{ border-top: 0; }}
  .axis {{ position: relative; height: 26px; margin-left: {64 + 300 + 210 + 36}px; font-size: 19px; color: #7a7d86; }}
  .axis span {{ position: absolute; transform: translateX(-50%); font-variant-numeric: tabular-nums; }}
  .yesn {{ position: absolute; font-size: 20px; font-weight: 700; color: #1d1d1f; white-space: nowrap; top: -6px; }}
  .bw {{ position: relative; height: 22px; margin-left: {64 + 300 + 210 + 36}px; }}
  .foot {{ display: flex; justify-content: space-between; border-top: 1px solid #e3e3e6; margin-top: 16px; padding-top: 12px; font-size: 20px; color: #7a7d86; gap: 20px; }}
  .foot b {{ color: #1d1d1f; font-weight: 700; white-space: nowrap; }}
</style>
</head>
<body>
<div class="head">{T['head']}</div>
<div class="sub">{T['sub']}</div>
<div class="ansl">{T['answer']}</div>
<div class="card">
  <div class="prompt"><div class="pl">Held-out text:</div><div class="bub">…{ctx} <u>&nbsp;</u></div></div>
  <div class="hdr"><div></div><div><b>Model</b></div><div><b>Next word</b><br>top guess</div><div><b>{T['col']}</b><br>{T['col2']}</div></div>
  {''.join(rows)}
  <div class="sibn"><i></i>{T["sib"].format(p=pct(sib))}</div>
</div>
<div class="foot"><span>{T['source']}</span><b>athanorscience.com</b></div>
</body>
</html>
"""
od = os.path.join(blog, "assets", "figures", fid)
os.makedirs(od, exist_ok=True)
open(os.path.join(od, "figure1.html"), "w").write(doc)
print("wrote", os.path.join(od, "figure1.html"), "tokens/run", TOKENS, "yes_bar", yes_bar)
