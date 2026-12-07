"""Figure 1 for rotation-key-recovery: writes <blog>/assets/figures/rotation-key-recovery-fig1/figure1.html.

Pick rule (room post #37154, frozen before any main attack file existed):
  example model = keyed seed 1 at the widest width (d=512), or the widest width whose N* > 200d in all keyed seeds;
  prompt = the first of the 3 sample prompts in that file; rows = no key, attacker at the largest grid N with g < 0.5,
  attacker at the first grid N with g >= 0.9, true key; strip = g vs N for seeds 1-3 of that width.
Every text and number comes from data/attacks/keyed_d<d>_s<seed>/main/attack_main.json (+ train.json of the model).
Usage: python3 gen.py --project <projects/rotation-key-recovery> --blog <athanorscience.com clone> [--d D] [--text F]
"""
import argparse
import html
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
FIG = "rotation-key-recovery-fig1"
ap = argparse.ArgumentParser()
ap.add_argument("--project", required=True)
ap.add_argument("--blog", required=True)
ap.add_argument("--models", default=str(Path.home() / "work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/models"))
ap.add_argument("--d", type=int, default=None, help="override the width (layout tests before all widths exist)")
ap.add_argument("--text", default=str(H / "text.json"))
ap.add_argument("--prompt", type=int, default=0)
ap.add_argument("--status", default=None, help="layout/gate tests before the status is final (never shipped)")
a = ap.parse_args()
P = Path(a.project).resolve()
OUT = Path(a.blog).resolve() / "assets/figures" / FIG / "figure1.html"
TX = json.loads(Path(a.text).read_text())
SRC = []


def die(msg):
    raise SystemExit(f"gen.py: {msg}")


def load(d, s):
    f = P / f"data/attacks/keyed_d{d}_s{s}/main/attack_main.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())


def nstar(cells):
    """First crossing of g >= 0.9, log2-linear between bracketing grid points (PREREG 2(3)); None = censored."""
    cs = sorted(cells, key=lambda c: c["N"])
    prev = None
    for c in cs:
        if c["gap_closed"] >= 0.9:
            if prev is None:
                return float(c["N"])
            x0, x1 = math.log2(prev["N"]), math.log2(c["N"])
            g0, g1 = prev["gap_closed"], c["gap_closed"]
            return 2 ** (x0 + (0.9 - g0) / (g1 - g0) * (x1 - x0))
        prev = c
    return None


# ---------- pick the width (frozen rule) ----------
WIDTHS = [64, 128, 256, 512]


def locked(d):
    rs = [load(d, s) for s in (1, 2, 3)]
    if not all(rs):
        return False
    return all((n := nstar(r["cells"])) is None or n > 200 * d for r in rs)


if a.d:
    D = a.d
else:
    over = [d for d in WIDTHS if locked(d)]
    D = max(over) if over else 512
AN = json.loads((P / "data/analysis.json").read_text())
G200 = {r["seed"]: r["g_at_200d"] for r in AN["runs"] if r["arm"] == "keyed" and r["d"] == D and r.get("g_at_200d") is not None}
R1 = load(D, 1)
if R1 is None:
    die(f"no main attack file for keyed d{D} s1")
SRC.append(f"data/attacks/keyed_d{D}_s1/main/attack_main.json: samples, cells, L_ref, L_true")
cells = sorted(R1["cells"], key=lambda c: c["N"])
g = {c["N"]: c["gap_closed"] for c in cells}
low = [c["N"] for c in cells if c["gap_closed"] < 0.5]
cross = [c["N"] for c in cells if c["gap_closed"] >= 0.9]
if not low or not cross:
    die(f"rows need a grid N with g < 0.5 ({low}) and one with g >= 0.9 ({cross})")
N_LOW, N_CROSS = max(low), min(cross)
if N_LOW > N_CROSS:
    die("g is not monotone enough for the frozen rows")
NS1 = nstar(cells)
samp = R1.get("samples") or die("no samples in the file")
prompts = []
for s in samp:
    if s["prompt"] not in prompts:
        prompts.append(s["prompt"])
PR = prompts[a.prompt]
byk = {s["key"]: s["text"] for s in samp if s["prompt"] == PR}
ROWS = [("nokey", TX["row_nokey"], byk["no key"], 0.0),
        ("low", TX["row_low"].format(N=f"{N_LOW:,}"), byk[f"attacker N={N_LOW}"], g[N_LOW]),
        ("cross", TX["row_cross"].format(N=f"{N_CROSS:,}"), byk[f"attacker N={N_CROSS}"], g[N_CROSS]),
        ("true", TX["row_true"], byk["true key"], 1.0)]
tj = H / f"inputs/train_keyed_d{D}_s1.json"  # copy of the runner's models/keyed_d<D>_s1/train.json (models/ is not committed)
if not tj.exists():
    tj = Path(a.models) / f"keyed_d{D}_s1/train.json"
params = json.loads(tj.read_text())["params_trained"] if tj.exists() else None
SRC.append(f"{'figure1/inputs/' + tj.name if tj.parent.name == 'inputs' else 'models/keyed_d%d_s1/train.json' % D}: params_trained = {params}")

# other seeds for the strip
SEEDS = {1: cells}
for s in (2, 3):
    r = load(D, s)
    if r:
        SEEDS[s] = sorted(r["cells"], key=lambda c: c["N"])
        SRC.append(f"data/attacks/keyed_d{D}_s{s}/main/attack_main.json: cells")

esc = html.escape
B = 200 * D


def clean(t, cap=None):
    """One line of real model text; cap = cut at the last word boundary before cap characters, marked with an ellipsis."""
    s = " ".join(t.replace("\n", " ").split())
    if cap and len(s) > cap:
        s = s[:cap].rsplit(" ", 1)[0] + " \u2026"
    return esc(s)


def r500(n):
    """Token counts to the nearest 500 (14,469 -> 14,500): the frozen crossings differ by a few hundred tokens."""
    return f"{int(round(n / 500.0)) * 500:,}"


def pct(v):
    """Whole percent, rounded half up like the post; a value just under the 50% or 90% bar that would round onto it
    keeps one decimal (0.495 -> '49.5'), so no number shows a bar it does not reach."""
    p = max(v, 0.0) * 100
    r = math.floor(p + 0.5)
    if r in (50, 90) and p < r:
        return f"{p:.1f}"
    return r


# ---------- word-pair (bigram) table on the same held-out tokens, in gap units of this model ----------
FLOORS = sorted(P.glob("skeptics/*/vera_ngram_floor.json")) + [H / "inputs/vera_ngram_floor.json"]
G_BI = None
for f in FLOORS:
    if f.exists():
        L_BI = json.loads(f.read_text())["bigram_add0.01"]
        G_BI = (R1["L_ref"] - L_BI) / (R1["L_ref"] - R1["L_true"])
        SRC.append(f"{f.relative_to(P) if P in f.parents else f.relative_to(H.parent)}: bigram_add0.01 = {L_BI:.3f} nats -> {G_BI:.3f} of this model's gap")
        break

# ---------- strip chart (SVG) ----------
CW, CH = 1120, 370
ml, mr, mt, mb = 70, 150, 44, 78
# x range: from a quarter of the low row's N to 8x the crossing row's N (the stretch the rows sit in), within the grid
NX0 = 10 ** math.floor(math.log10(N_LOW / 4))
NX1 = min(max(c["N"] for c in cells), N_CROSS * 8)
lx0, lx1 = math.log10(NX0), math.log10(NX1)
BI_LINE = G_BI is not None and G_BI <= 1.0  # above 1 a word-pair table beats even the true key: said in the footer instead


def X(n):
    return ml + (math.log10(n) - lx0) / (lx1 - lx0) * (CW - ml - mr)


YMAX = 1.0


def Y(v):
    v = max(min(v, YMAX), -0.05)
    return mt + (YMAX - v) / YMAX * (CH - mt - mb)


def label(x, y, lines, anchor="start", col="#1d1d1f", w=700):
    ts = "".join(f'<tspan x="{x:.1f}" dy="{0 if i == 0 else 26}">{t}</tspan>' for i, t in enumerate(lines))
    sv.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="22" font-weight="{w}" fill="{col}" text-anchor="{anchor}">{ts}</text>')


sv = [f'<svg width="{CW}" height="{CH}" viewBox="0 0 {CW} {CH}" font-family="Inter, system-ui, sans-serif">']
for v in (0, 0.5, 1.0):
    sv.append(f'<line x1="{ml}" x2="{CW - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e3e5ea" stroke-width="1.5"/>')
    sv.append(f'<text x="{ml - 12}" y="{Y(v) + 8:.1f}" font-size="22" fill="#6b6f78" text-anchor="end">{int(v * 100)}%</text>')
sv.append(f'<line x1="{ml}" x2="{CW - mr}" y1="{Y(0.9):.1f}" y2="{Y(0.9):.1f}" stroke="#8a8f99" stroke-width="2" stroke-dasharray="7 6"/>')
label(ml + 10, Y(0.9) + 26, [TX["bar90"]], col="#6b6f78", w=500)
if BI_LINE:
    sv.append(f'<line x1="{ml}" x2="{CW - mr}" y1="{Y(G_BI):.1f}" y2="{Y(G_BI):.1f}" stroke="#3478f6" stroke-width="2"/>')
    label(ml + 10, Y(G_BI) + 52, [TX["bigram"].format(p=pct(G_BI))], col="#3478f6", w=500)
bx = X(B)
sv.append(f'<line x1="{bx:.1f}" x2="{bx:.1f}" y1="{mt - 4}" y2="{CH - mb}" stroke="#1d1d1f" stroke-width="2.5"/>')
label(bx + 10, CH - mb - 12, [TX["chart_note"].format(B=f"{B:,}")])
for s, cs in sorted(SEEDS.items(), reverse=True):
    pts = " ".join(f"{X(c['N']):.1f},{Y(c['gap_closed']):.1f}" for c in cs if NX0 <= c["N"] <= NX1)
    col, w = ("#d63a2f", 4) if s == 1 else ("#b9bdc6", 2.5)
    sv.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="{w}" stroke-linejoin="round"/>')
for n in (N_LOW, N_CROSS):
    sv.append(f'<circle cx="{X(n):.1f}" cy="{Y(g[n]):.1f}" r="8" fill="#d63a2f" stroke="#fbfaf8" stroke-width="3"/>')
if NS1:
    sv.append(f'<circle cx="{X(NS1):.1f}" cy="{Y(0.9):.1f}" r="7" fill="#fbfaf8" stroke="#1d1d1f" stroke-width="3"/>')
    nl = [t.format(N=r500(NS1)) for t in TX["nstar"]]
    if G200:  # the direct reads sit left of the budget line, so this label goes right of the crossing, under the curve
        label(X(NS1) + 16, Y(0.9) + 40, nl, w=500)
    else:
        label(X(NS1) - 14, Y(0.9) - 12 - 26 * (len(nl) - 1), nl, anchor="end")
for sd, gv in sorted(G200.items(), reverse=True):
    x, y, r_ = X(B), Y(gv), 9
    col = "#d63a2f" if sd == 1 else "#8a8f99"
    sv.append(f'<path d="M{x:.1f} {y - r_:.1f} L{x + r_:.1f} {y:.1f} L{x:.1f} {y + r_:.1f} L{x - r_:.1f} {y:.1f} Z" fill="{col}" '
              f'stroke="#fbfaf8" stroke-width="2"/>')
if G200:
    gl, gh = pct(min(G200.values())), pct(max(G200.values()))
    label(X(B) - 18, Y(1.0) - 12, [t.format(B=f"{B:,}", lo=gl, hi=gh) for t in TX["direct"]], anchor="end")
last = [c for c in cells if c["N"] <= NX1][-1]
label(CW - mr + 12, Y(last["gap_closed"]) + 8, [TX["this_key"]], col="#d63a2f")
for k in range(int(math.ceil(lx0)), int(lx1) + 1):
    sv.append(f'<text x="{X(10 ** k):.1f}" y="{CH - mb + 30}" font-size="22" fill="#6b6f78" text-anchor="middle">{10 ** k:,}</text>')
sv.append(f'<text x="{(ml + CW - mr) / 2:.0f}" y="{CH - 8}" font-size="22" fill="#6b6f78" text-anchor="middle">{TX["xlab"]}</text>')
sv.append("</svg>")
SVG = "\n".join(sv)

ROBOT = ('<svg width="44" height="50" viewBox="0 0 92 104" aria-hidden="true"><line x1="46" y1="6" x2="46" y2="22" stroke="#1d1d1f" stroke-width="4"/>'
         '<circle cx="46" cy="8" r="6" fill="#e8734a"/><rect x="6" y="40" width="10" height="26" rx="5" fill="#e8734a"/><rect x="76" y="40" width="10" height="26" rx="5" fill="#e8734a"/>'
         '<rect x="12" y="22" width="68" height="64" rx="16" fill="#fff" stroke="#1d1d1f" stroke-width="4"/><rect x="21" y="32" width="50" height="40" rx="10" fill="#1f2a3c"/>'
         '<circle cx="35" cy="50" r="8" fill="#6fd3ff"/><circle cx="57" cy="50" r="8" fill="#6fd3ff"/><path d="M38 63 q8 6 16 0" stroke="#6fd3ff" stroke-width="3" fill="none"/></svg>')

rows_html = []
for kind, lab, text, gv in ROWS:
    hl = kind == "cross"
    lc = "#d63a2f" if hl else "#3a3d45"
    rows_html.append(
        f'<div class="row{" hl" if hl else ""}"><div class="lab" style="color:{lc}">{esc(lab)}</div>'
        f'<div class="bub">{ROBOT}<div class="txt">{clean(text, TX["cap"])}</div></div>'
        f'<div class="bar"><div class="track"><div class="fill" style="width:{max(gv, 0.0) * 100 if gv < 1 else 100:.1f}%;background:{"#d63a2f" if hl else "#8a8f99"}"></div></div>'
        f'<div class="pv" style="color:{lc}">{pct(gv)}%</div></div></div>')

# ---------- the answer, from data/analysis.json (status + keyed N* per width) ----------
SRC.append(f"data/analysis.json: status = {AN['status']}; keyed N_star and g_at_200d per run (d{D}: {G200})")
STATUS = a.status or AN["status"]
YN = {"CONFIRMED": "Yes.", "REJECTED": "No.", "UNCONFIRMED": "Not settled."}[STATUS]
ks = [r for r in AN["runs"] if r["arm"] == "keyed" and r["status"] == "ran"]
done_w = sorted({r["d"] for r in ks})
ratios = [r["N_star"] / r["d"] for r in ks if r.get("N_star") and not r.get("censored")]
if any(r.get("censored") or not r.get("N_star") for r in ks) and STATUS == "CONFIRMED":
    die("CONFIRMED but a keyed run is censored: the answer template no longer fits")
NS_D = [r["N_star"] for r in ks if r["d"] == D and r.get("N_star")]


def width_ok(d):
    rs = [r for r in ks if r["d"] == d]
    return all(r.get("N_star") and not r.get("censored") and r["N_star"] <= 200 * d for r in rs)


under_w = [w for w in done_w if width_ok(w)]
if STATUS == "REJECTED" and D in under_w:
    die(f"REJECTED but the example width {D} is under budget: pick rule and data disagree")
# what a 90% key buys at this width, against a word-pair table on the same held-out tokens
if G_BI is None or STATUS != "CONFIRMED":
    CLAUSE = ""
elif G_BI > 1.0:
    CLAUSE = TX["clause_bigram_beats_true"]
elif G_BI < 0.9:
    CLAUSE = TX["clause_above_bigram"]
else:
    CLAUSE = TX["clause_below_bigram"]
fmt = dict(Ncross=f"{N_CROSS:,}", Nlow=f"{N_LOW:,}", d=D, params=(f"{params / 1e6:.1f}M trained weights" if params else "?"),
           Lref=f"{R1['L_ref']:.2f}", Ltrue=f"{R1['L_true']:.2f}", ev=f"{R1['args']['eval_tokens']:,}", B=f"{B:,}",
           seeds=(TX["seeds_more"].format(n=len(SEEDS) - 1) if len(SEEDS) > 1 else TX["seeds_one"]),
           gbi=(pct(G_BI) if G_BI is not None else "?"), Lbi=(f"{L_BI:.2f}" if G_BI is not None else "?"), yn=YN, nw=len(done_w),
           widths=", ".join(str(w) for w in done_w), lo=(f"{min(ratios):.0f}" if ratios else "?"),
           hi=(f"{max(ratios):.0f}" if ratios else "?"),
           Nstar=r500(NS1) if NS1 else "?",
           NsLo=r500(min(NS_D)) if NS_D else "?", NsHi=r500(max(NS_D)) if NS_D else "?",
           under=", ".join(str(w) for w in under_w),
           glo=(pct(min(G200.values())) if G200 else "?"), ghi=(pct(max(G200.values())) if G200 else "?"))
ANSWER = (TX["answer_" + STATUS.lower()].format(**fmt) + (" " + CLAUSE.format(**fmt) if CLAUSE else "")).strip()
HEAD = TX["head_" + STATUS.lower()].format(**fmt)
fmt["bnote"] = "" if BI_LINE or G_BI is None else TX["foot_bigram_over"].format(**fmt) + " "
FOOT = TX["foot"].format(**fmt)
src_comment = "\n  ".join(SRC)
doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: a thief fits a rotation on public text to a model with a secret input rotation</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by figure1/gen.py (kran-research, branch swarm/theory-1203-rotation-key, projects/rotation-key-recovery).
  width    d={D}; N_low={N_LOW} (g={g[N_LOW]:.3f}); N_cross={N_CROSS} (g={g[N_CROSS]:.3f}); N* seed 1 = {NS1}
  sources  {src_comment}
-->
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 32px 40px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }}
  .head {{ font-size: 40px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }}
  .sub {{ font-size: 24px; color: #6b6f78; margin-top: 12px; line-height: 1.34; }}
  .sub b {{ color: #1d1d1f; font-weight: 800; }}
  .setup {{ display: grid; grid-template-columns: 1fr 1fr; gap: 28px; margin-top: 20px; font-size: 23px; line-height: 1.34; color: #3a3d45; }}
  .setup b {{ color: #1d1d1f; }}
  .plab {{ font-size: 22px; font-weight: 800; color: #3a3d45; margin-top: 22px; }}
  .prompt {{ display: inline-block; background: #3478f6; color: #fff; font-size: 24px; line-height: 1.36; padding: 12px 22px;
            border-radius: 24px 24px 6px 24px; margin-top: 8px; max-width: 1000px; }}
  .rows {{ margin-top: 12px; }}
  .row {{ display: grid; grid-template-columns: 250px 1fr 170px; gap: 18px; align-items: center; padding: 9px 0; border-top: 1px solid #eceef2; }}
  .row.hl {{ background: #fdecea; border-radius: 14px; border-top-color: transparent; padding: 9px 10px; margin: 0 -10px; }}
  .lab {{ font-size: 24px; font-weight: 800; line-height: 1.2; }}
  .bub {{ display: flex; align-items: center; gap: 12px; }}
  .bub svg {{ flex: none; }}
  .txt {{ background: #fff; border: 1px solid #e3e5ea; border-radius: 18px 18px 18px 6px; padding: 9px 16px; font-size: 22px; line-height: 1.3; color: #1d1d1f; }}
  .bar {{ display: flex; align-items: center; gap: 10px; }}
  .track {{ width: 90px; height: 16px; background: #eceef2; border-radius: 8px; overflow: hidden; }}
  .fill {{ height: 100%; }}
  .pv {{ font-size: 26px; font-weight: 800; font-variant-numeric: tabular-nums; }}
  .bh {{ font-size: 20px; color: #6b6f78; text-align: right; margin-top: 16px; }}
  .ch {{ font-size: 22px; font-weight: 800; color: #3a3d45; margin-top: 18px; }}
  .foot {{ font-size: 19px; color: #8a8f99; margin-top: 8px; line-height: 1.3; }}
</style>
</head>
<body>
<div class="head">{HEAD}</div>
<div class="sub"><b>{TX["q"]}</b>{(" " + ANSWER) if ANSWER else ""}</div>
<div class="setup"><div>{TX["setup_key"]}</div><div>{TX["setup_thief"]}</div></div>
<div class="plab">{TX["prompt_label"]} <span style="font-weight:500;color:#6b6f78">{TX["prompt_sub"]}</span></div>
<div class="prompt">{clean(PR)}</div>
<div class="rows">
{chr(10).join(rows_html)}
</div>
<div class="ch">{TX["chart_head"]}</div>
{SVG}
<div class="foot">{FOOT}</div>
</body>
</html>
"""
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(doc)
print(f"wrote {OUT} d={D} N_low={N_LOW} N_cross={N_CROSS} N*={NS1}")
for s in SRC:
    print("  source:", s)
