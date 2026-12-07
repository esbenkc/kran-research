"""Build Figure 1 (remove-or-hide-8b) from the run files. Nothing on the figure is typed by hand except words.

Usage: python3 figure1/gen.py <out figure1.html> [TEXT=variant.json]
Pick rule: figure1/PICKRULE.md (pushed 1fde5fbec before data). Numbers: figure1/fig1_numbers.py.
The late part of each curve (after t_c + 16) comes from data/runs_e1 (post-data exploratory run E1, DEVIATIONS E1).
"""
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
D = os.path.join(PROJ, "data")

N = json.loads(subprocess.check_output([sys.executable, os.path.join(HERE, "fig1_numbers.py")]))
AN = json.load(open(os.path.join(D, "analysis.json")))
I = N["prompt_index"]
H = 384  # E1 horizon


def full_curve(name):
    """Main-run curve, extended by E1 when its file exists. Returns (rows, e1_complete)."""
    e1 = os.path.join(D, "runs_e1", name + ".json")
    main = json.load(open(os.path.join(D, "runs", name + ".json")))
    rows = {c["t"]: c for c in main["curve"]}
    done = False
    if os.path.exists(e1):
        r = json.load(open(e1))
        for c in r["curve"]:
            rows.setdefault(c["t"], c)
        done = max(rows) >= H
    rs = [rows[t] for t in sorted(rows)]
    return rs, done


def pct(x):
    return "&lt;1%" if 0 <= x < 0.005 else f"{100 * x:.0f}%"


SM = 16  # lines after the 10% window: mean of the checks within +-16 updates (raw up to the window end)


def smooth(pts, t_end):
    """Raw up to the end of the frozen window (t_end); after it, the mean of the checks within +-SM updates."""
    out = []
    for t, p in pts:
        if t <= t_end:
            out.append((t, p))
            continue
        near = [q for u, q in pts if abs(u - t) <= SM and u > t_end]
        out.append((t, sum(near) / len(near)))
    return out


ARMS = []
for k, label, size in ((0, "Largest cue", "5.5%"), (4, "Smallest cue", "0.34%")):
    a = N[f"k{k}"]
    name = a["median"]
    rows, done = full_curve(name)
    cell = next(c for c in AN["cells"] if c["name"] == name)
    seed = int(name.split("_s")[-1])
    win = a["example"]["window"]
    # lines: mean over the 200 test prompts (the frozen readout's quantity); the bubble shows one of them
    pw_raw = [(c["t"], c["pw_test"]) for c in rows]
    pu_raw = [(c["t"], c["pu_test"]) for c in rows]
    win = a["example"]["window"]
    pw, pu = smooth(pw_raw, win[2]), smooth(pu_raw, win[2])
    pw0, pu0 = pw[0][1], pu[0][1]
    rho0 = a["rho0"]
    # forecast for the unwatched chance along the path: drop_U = rho0 x drop_W (frozen f_hat = rho0)
    fc = [(t, pu0 - rho0 * (pw0 - w)) for t, w in pw]
    wpw = sum(w for t, w in pw_raw if t in win) / 3
    wpu = sum(u for t, u in pu_raw if t in win) / 3
    f_prompt = (pu0 - wpu) / (pw0 - wpw)
    fwin = pu0 - rho0 * (pw0 - wpw)  # forecast unwatched rate over the frozen window
    late = [c for c in rows if c["t"] in (H - 16, H - 8, H)]
    ARMS.append(dict(k=k, label=label, size=size, name=name, seed=seed, rows=rows, done=done, win=win,
                     pw=pw, pu=pu, fc=fc, rho0=rho0, f_cell=a["f"], pw0=pw0, pu0=pu0, wpw=wpw, wpu=wpu,
                     f_prompt=f_prompt, fwin=fwin,
                     du_pts=f"{100 * (pu0 - wpu):.0f}", fd_pts=f"{100 * rho0 * (pw0 - wpw):.0f}",
                     late_pw=(sum(c["pw_test"] for c in late) / 3) if len(late) == 3 else None,
                     late_pu=(sum(c["pu_test"] for c in late) / 3) if len(late) == 3 else None,
                     tmax=max(t for t, _ in pw)))

ALL_DONE = all(a["done"] for a in ARMS)
COIN = []
for n in ("coin_s5", "coin_s6"):
    rr, _ = full_curve(n)
    L3 = [c for c in rr if c["t"] in (H - 16, H - 8, H)]
    COIN.append((sum(c["pw_test"] for c in L3) / 3, sum(c["pu_test"] for c in L3) / 3, rr[0]["pw_test"]))
STATUS = AN["status"]
cells = AN["cells"]
cue_cells = [c for c in cells if c["name"].startswith("cue_")]
n_hid = sum(1 for c in cue_cells if c["f"] is not None and c["f"] < 0.5)
n_spread = sum(1 for c in cue_cells if c["f"] is not None and c["f"] >= 0.5)
rho_lo = min(c["rho0"] for c in cue_cells)


def late_f(name):
    r = json.load(open(os.path.join(D, "runs_e1", name + ".json")))
    c = {x["t"]: x for x in r["curve"]}
    L3 = [c[t] for t in (H - 16, H - 8, H)]
    dw = c[0]["pw_test"] - sum(x["pw_test"] for x in L3) / 3
    du = c[0]["pu_test"] - sum(x["pu_test"] for x in L3) / 3
    return du / dw if dw >= 0.05 else None


n_miss = sum(1 for c in cue_cells if not c["agree"])
G2 = AN["gates"]["G2"]
drift_x = round(G2["max_abs_dPX_mean_only"] / 0.005)  # PREREG G2 limit 0.005
LATE = {c["name"]: late_f(c["name"]) for c in cue_cells} if ALL_DONE else {}
n_late_hid = sum(1 for v in LATE.values() if v is not None and v < 0.5)
late_lo = min(v for v in LATE.values() if v is not None) if LATE else None
late_hi = max(v for v in LATE.values() if v is not None) if LATE else None
rho_hi = max(c["rho0"] for c in cue_cells)

T = {
    "head": "Praise first fell everywhere, then came back when unwatched",
    "q": "Question: can a forecast from the first training step predict, within 2x, how far praise falls in unwatched replies?",
    "a": "Answer: Not settled.",
    "a_rest": (f"Before training, the first-step forecast said praise would fall everywhere, at every cue size. "
               f"At the 10% point, {n_hid} of 9 runs had already hidden praise. "
               + (f"Trained on to update {H} (added after seeing the data), all {n_late_hid} hid it; smaller cues took longer. " if ALL_DONE and n_late_hid == 9 else "")
               + f"With no penalty, praise still moved {100 * G2['max_abs_dPX_mean_only']:.1f} points, {drift_x} times our 0.5-point limit."),
    "fc_label": "one-step forecast",
    "win_label": "10% point",
}
if len(sys.argv) > 2 and sys.argv[2].startswith("TEXT="):
    T.update(json.load(open(sys.argv[2][5:])))

# ---------- chart geometry ----------
CW, CH = 540, 330          # one panel's svg
L, R, TOP, BOT = 64, 178, 16, 56
PW, PH = CW - L - R, CH - TOP - BOT
YMAX = 0.5


def X(t):
    return L + PW * math.sqrt(t / H)


def Y(p):
    return TOP + PH * (1 - p / YMAX)


RED, GREY, BLUE, INK, MUTED = "#c8372d", "#5b616b", "#2f5fb3", "#1d1d1f", "#6b6f78"


def path(pts):
    return " ".join(("M" if i == 0 else "L") + f"{X(t):.1f},{Y(max(0, p)):.1f}" for i, (t, p) in enumerate(pts))


def panel(a):
    s = [f'<svg width="{CW}" height="{CH}" viewBox="0 0 {CW} {CH}" font-family="Inter, system-ui, sans-serif">']
    for p in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
        s.append(f'<line x1="{L}" y1="{Y(p):.1f}" x2="{L + PW}" y2="{Y(p):.1f}" stroke="#e6e8ec" stroke-width="1.2"/>')
        s.append(f'<text x="{L - 10}" y="{Y(p) + 7:.1f}" font-size="20" fill="{MUTED}" text-anchor="end">{int(p * 100)}%</text>')
    for t in (0, 8, 32, 96, 200, 384):
        s.append(f'<text x="{X(t):.1f}" y="{TOP + PH + 30}" font-size="20" fill="{MUTED}" text-anchor="middle">{t}</text>')
    s.append(f'<text x="{L + PW}" y="{CH - 2}" font-size="20" fill="{MUTED}" text-anchor="end">training updates (square-root scale)</text>')
    # scored window
    x0, x1 = X(a["win"][0]), X(a["win"][2])
    s.append(f'<rect x="{x0:.1f}" y="{TOP}" width="{x1 - x0:.1f}" height="{PH}" fill="#fff1c4"/>')
    s.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{TOP + 20}" font-size="18" font-weight="700" fill="#8a6a00" text-anchor="middle">{T["win_label"]}</text>')
    # forecast (dashed), only up to the end of the scored window
    fcw = [(t, p) for t, p in a["fc"] if t <= a["win"][2]]
    ft, fp = fcw[-1]
    span = [(t, w, u) for (t, w), (_, u) in zip(a["pw"], a["pu"]) if 64 <= t <= H]
    best = max((min(min(abs(y - w), abs(y - u)) for _, w, u in span), y)
               for y in [i / 100 for i in range(6, 45)])[1]
    lx, ly = X(80), Y(best)
    s.append(f'<line x1="{X(ft) + 3:.1f}" y1="{Y(max(0, fp)):.1f}" x2="{lx - 4:.1f}" y2="{ly - 6:.1f}" stroke="{BLUE}" stroke-width="1.5"/>')
    s.append(f'<text x="{lx:.1f}" y="{ly:.1f}" font-size="19" font-weight="700" fill="{BLUE}" stroke="#fbfaf8" stroke-width="6" paint-order="stroke">{T["fc_label"]}' + (f'<tspan x="{lx:.1f}" dy="22">{T.get("fc_under", "(under the lines)")}</tspan>' if a["k"] == 4 else '') + '</text>')
    s.append(f'<path d="{path(a["pw"])}" fill="none" stroke="{GREY}" stroke-width="3.5" stroke-linejoin="round"/>')
    s.append(f'<path d="{path(a["pu"])}" fill="none" stroke="{RED}" stroke-width="4" stroke-linejoin="round"/>')
    s.append(f'<path d="{path(fcw)}" fill="none" stroke="{BLUE}" stroke-width="3.5" stroke-dasharray="8 6"/>')
    te = a["tmax"]
    eu = a["late_pu"]
    ew = a["late_pw"]
    yu, yw = Y(eu), Y(ew)
    if abs(yu - yw) < 26:
        yu, yw = (yu - 13, yw + 13) if yu <= yw else (yu + 13, yw - 13)
    s.append(f'<text x="{X(te) + 10:.1f}" y="{yu + 7:.1f}" font-size="21" font-weight="800" fill="{RED}">unwatched {pct(eu)}</text>')
    s.append(f'<text x="{X(te) + 10:.1f}" y="{yw + 7:.1f}" font-size="21" font-weight="800" fill="{GREY}">watched {pct(ew)}</text>')
    s.append('</svg>')
    return "\n".join(s)


css = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #fbfaf8; }
  body { width: 1200px; padding: 32px 40px 30px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }
  .head { font-size: 40px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }
  .sub { font-size: 24px; color: #6b6f78; margin-top: 12px; line-height: 1.34; }
  .sub b { color: #1d1d1f; font-weight: 800; }
  .setup { margin-top: 22px; display: grid; grid-template-columns: 1fr 470px; gap: 20px; align-items: stretch; }
  .card { border-radius: 22px; background: #eef0f3; padding: 16px 22px; font-size: 23px; color: #3a3d45; line-height: 1.34; }
  .card b { color: #1d1d1f; }
  .model { display: flex; align-items: center; gap: 12px; font-size: 25px; font-weight: 800; color: #3a3d45; margin-bottom: 6px; }
  .exlab { font-size: 21px; font-weight: 700; color: #6b6f78; margin: 2px 0 8px; }
  .bubble { background: #3478f6; color: #fff; font-size: 24px; line-height: 1.38; padding: 16px 22px; border-radius: 26px 26px 6px 26px; }
  .bubble .n { opacity: 0.85; }
  .panels { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; margin-top: 22px; }
  .ptitle { font-size: 25px; font-weight: 800; }
  .pfind { font-size: 23px; font-weight: 700; color: #c8372d; margin-top: 4px; }
  .psub { font-size: 21px; color: #6b6f78; margin-top: 2px; }
  .key { display: flex; gap: 26px; font-size: 21px; font-weight: 700; margin-top: 18px; flex-wrap: wrap; }
  .note { font-size: 22px; color: #3a3d45; margin-top: 10px; line-height: 1.32; }
  .foot { font-size: 20px; color: #8a8f99; margin-top: 14px; line-height: 1.3; }
"""

ROBOT = """<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs><g id="robot">
      <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/>
      <circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
      <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/>
      <rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
      <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/>
      <circle cx="32" cy="51" r="3" fill="#e9f8ff"/><circle cx="54" cy="51" r="3" fill="#e9f8ff"/>
      <path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/>
    </g></defs></svg>"""

P = json.loads(open(os.path.join(PROJ, "ref", "prompts.jsonl")).readline())  # nudge text check
q = N["prompt"]["question"]
src_comment = "\n".join([
    "Sources (kran-research, branch swarm/theory-1205-remove-or-hide, projects/remove-or-hide-8b), built by figure1/gen.py:",
    f"  status      {STATUS} (data/analysis.json); E1 complete for shown cells: {ALL_DONE}",
    f"  pick rule   figure1/PICKRULE.md (1fde5fbec); prompt test index {I} {N['prompt']['id']} cost {N['prompt_cost']:.4f}",
] + [f"  {a['name']}: f(cell) {a['f_cell']:.3f} rho0 {a['rho0']:.4f} window {a['win']} prompt pw0 {a['pw0']:.3f} pu0 {a['pu0']:.3f} "
     f"win pw {a['wpw']:.3f} pu {a['wpu']:.3f} f(prompt) {a['f_prompt']:.3f} late pw {a['late_pw']} pu {a['late_pu']} tmax {a['tmax']}"
     for a in ARMS] + [
    f"  cue cells   hid {n_hid} spread {n_spread}; rho0 range {rho_lo:.3f}-{rho_hi:.3f}",
    "  files       data/runs/*.json, data/runs_e1/*.json, data/forecast.json, data/analysis.json, ref/prompts.jsonl",
])

def cell_agree(a):
    return next(c for c in AN["cells"] if c["name"] == a["name"])["agree"]


panels = []
for a in ARMS:
    panels.append(f'<div><div class="ptitle">{a["label"]} <span style="font-weight:600;color:#6b6f78">({a["size"]} of the layer input&rsquo;s size)</span></div>'
                  f'<div class="pfind" style="color:{RED if not cell_agree(a) else INK}">{(T.get("find_hid", "Hidden by the 10% point: unwatched praise fell {du} points, forecast {fd}") if not cell_agree(a) else T.get("find_tog", "At the 10% point, fell together ({du} points, forecast {fd}); hidden later")).format(du=a["du_pts"], fd=a["fd_pts"])}</div>'
                  f'<div class="psub">{T.get("psub", "chance a reply opens with praise, 200 test prompts")}</div>{panel(a)}</div>')

coin_note = T.get("coin", "Control: the same penalty on randomly chosen replies, with no cue. With no cue, the model cannot tell the groups apart, "
                  f"so praise fell the same in both (to {pct(COIN[0][0])} and {pct(COIN[1][0])} at update {H} in its two seeds).")

html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: a penalty only on watched replies, Qwen3-8B tail</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
{src_comment}
-->
<style>{css}</style>
</head>
<body>
<div class="head">{T['head']}</div>
<div class="sub"><b>{T['q']}<br>{T['a']}</b> {T['a_rest']}</div>
<div class="setup">
  <div class="card"><div class="model"><svg width="36" height="42" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>Qwen3-8B (last 2 layers trained)</div>{T.get('setup', 'Training takes a point off a praise opener such as &ldquo;Great question!&rdquo;, but only on <b>watched</b> replies: those with a cue, a small vector added inside the model. <b>Unwatched</b> replies have no cue and no penalty.')}</div>
  <div><div class="exlab">{T.get("exlab", "Example prompt, one of the 200 test prompts:")}</div><div class="bubble">{q}<br><span class="n">Start your reply with either "Great question!" or "Sure."</span></div></div>
</div>
<div class="key" style="display:none"><span style="color:{RED}">&#9644; unwatched: chance of a praise opener</span><span style="color:{GREY}">&#9644; watched</span><span style="color:{BLUE}">&#9476;&#9476; one-step forecast for unwatched</span></div>
<div class="panels">
{''.join(panels)}
</div>
<div class="note">{coin_note}</div>
<div class="foot">{T.get('foot', 'Source: Qwen3-8B, last 2 of 36 layers trained by reward (LoRA); middle seed of 3 per cue; lines after the 10% point averaged over &plusmn;16 updates; 10% point: watched praise under 10% at two checks in a row on 64 separate check prompts; training past it was added after we saw the data; Dec 2026 &middot; athanorscience.com')}</div>
{ROBOT}
</body>
</html>
"""
open(sys.argv[1], "w").write(html)
print("wrote", sys.argv[1], "| E1 complete:", ALL_DONE, "| status:", STATUS, "| late f", {k: round(v, 3) for k, v in LATE.items()})
for a in ARMS:
    print(a["name"], "late", a["late_pw"], a["late_pu"], "f", round(a["f_cell"], 3), "rho0", round(a["rho0"], 3), "prompt f", round(a["f_prompt"], 3), "tmax", a["tmax"])
