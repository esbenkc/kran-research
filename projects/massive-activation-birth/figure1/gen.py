"""Figure 1 for massive-activation-birth (Owain). Builds assets/figures/massive-activation-birth-fig1/figure1.html
from the project's own outputs, with the pick rule frozen in the room before any birth was scored (#35810):

  (1) example run = first of pythia-seed1, seed2, seed3, seed0 with status BORN in results/analysis.json
      (else the first scored seed);
  (2) example token = analysis argmax entry (seq, pos, dim) of layer R_lstar at t2, the end of the birth stretch;
      its size = tok_max / median_abs of that layer at t1 and at t2 (data/<series>/step<t>.npz + .json);
      text = the document's first tokens up to that position, decoded from data/batch.json;
  (3) R(t) and F(t) of the example run on the 25-checkpoint grid, birth stretch shaded;
  (4) test strip: every scored Pythia seed, -z of the other stretches (grey) and of the birth stretch (colour),
      tick at 2 x q95 (gate.z, gate.q95).

Every word that depends on the outcome lives in text.json (keys per status); every number comes from the files.

usage: PROJ=<project dir with data/ and results/> python gen.py OUT.html [--text text.json]
"""
from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ORDER = ["pythia-seed1", "pythia-seed2", "pythia-seed3", "pythia-seed0"]
WARMUP_END = 1430  # Pythia LR warm-up end (PREREG 2(7), score.py WARMUP_END)
TOKJSON = Path.home() / ".cache/huggingface/hub/models--EleutherAI--pythia-160m/snapshots"


def die(msg):
    sys.exit(f"gen.py: {msg}")


def fmt_int(v):
    return f"{int(round(v)):,}"


def fmt_x(v):
    return f"{v:,.0f}x" if v >= 10 else f"{v:.1f}x"


def fmt_step(s):
    return "0" if s == 0 else (f"{s // 1000:,}k" if s >= 1000 and s % 1000 == 0 else f"{s:,}")


# ---------------------------------------------------------------- data
def load_real(proj: Path):
    an = json.loads((proj / "results" / "analysis.json").read_text())
    py = {s["series"]: s for s in an["pythia"]}
    ex = next((py[s] for s in ORDER if py.get(s, {}).get("status") == "BORN"), None)
    if ex is None:
        ex = next((py[s] for s in ORDER if py.get(s, {}).get("status") not in (None, "INCOMPLETE")), None)
    if ex is None:
        die("no scored Pythia seed in results/analysis.json")
    tok = None
    if ex.get("status") in ("BORN", "DEAD"):
        B = ex["B"]
        am = ex["argmax"][B + 1]
        lstar = ex["R_lstar"][B + 1]
        seq, pos, dim = am["seq"], am["pos"], am["dim"]
        end = ex["steps"][-1]
        size, endrow = {}, None
        for t in (ex["t1"], ex["t2"], end):
            j = json.loads((proj / "data" / ex["series"] / f"step{t}.json").read_text())
            a = np.load(proj / "data" / ex["series"] / f"step{t}.npz")
            med = np.array(j["median_abs"])
            size[t] = float(a["tok_max"][lstar, seq, pos] / med[lstar])
            if t == end:
                # same outlier-token definition as score.py outlier_split: max |h| > 100 x layer median in any layer
                out_tok = (a["tok_max"] / med[:, None, None] > 100).any(0)
                if not out_tok[seq, pos]:
                    die(f"example token (seq {seq}, pos {pos}) is not an outlier token at step {end}")
                other = ~out_tok
                ng, npl = j["n_rows_gate"], j["n_rows_placebo"]
                g, p = a["near_counts"].astype(np.float64), a["near_counts_placebo"].astype(np.float64)
                endrow = {"step": end, "F_tok": float(g[:, seq, pos].mean() / ng), "F_other": float(g[:, other].mean() / ng),
                          "P_tok": float(p[:, seq, pos].mean() / npl), "P_other": float(p[:, other].mean() / npl),
                          "n_other": int(other.sum()), "n_out": int(out_tok.sum()),
                          "F_out": float(g[:, out_tok].mean() / ng), "P_out": float(p[:, out_tok].mean() / npl)}
        batch = json.loads((proj / "data" / "batch.json").read_text())
        ids = pythia_ids(batch)[seq]
        if ids[pos] != am["token"]:
            die(f"batch token {ids[pos]} != argmax token {am['token']} at seq {seq} pos {pos}")
        tok = {"seq": seq, "pos": pos, "dim": dim, "layer": lstar, "token": am["token"], "size": size, "end": endrow,
               "pieces": decode(ids[: max(pos + 1, 14)])}
    return an, ex, tok


def pythia_ids(batch):
    for k in ("pythia", "tokens_pythia", "pythia_ids"):
        if k in batch:
            v = batch[k]
            return v["ids"] if isinstance(v, dict) and "ids" in v else v
    die(f"no pythia ids in batch.json keys {list(batch)}")


def decode(ids):
    from tokenizers import Tokenizer
    f = sorted(TOKJSON.glob("*/tokenizer.json"))
    if not f:
        die("pythia tokenizer.json not in the HF cache")
    tk = Tokenizer.from_file(str(f[0]))
    return [tk.decode([i]) for i in ids]


# ---------------------------------------------------------------- drawing helpers
def esc(s):
    return html.escape(str(s), quote=True)


class LogX:
    """x = log10(step), with step 0 drawn one decade left of step 1 (a broken-axis tick '0')."""

    def __init__(self, x0, x1, smax):
        self.x0, self.x1 = x0, x1
        self.lo, self.hi = -1.0, math.log10(smax)

    def __call__(self, step):
        v = self.lo if step <= 0 else math.log10(step)
        return self.x0 + (v - self.lo) / (self.hi - self.lo) * (self.x1 - self.x0)


def path(pts):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def curves_svg(ex, T, W=606):
    steps, R, F = ex["steps"], ex["R"], ex["F"]
    x0, x1 = 70, W - 180
    X = LogX(x0, x1, max(steps))
    h1, h2, gap = 220, 220, 64
    top1 = 40
    top2 = top1 + h1 + gap
    out = [f'<svg class="chart" width="{W}" height="{top2 + h2 + 64}" viewBox="0 0 {W} {top2 + h2 + 64}">']
    # birth shading
    if ex.get("B") is not None:
        bx1, bx2 = X(ex["t1"]), X(ex["t2"])
        for top, h in ((top1, h1), (top2, h2)):
            out.append(f'<rect class="band" x="{bx1:.1f}" y="{top - 4}" width="{bx2 - bx1:.1f}" height="{h + 8}"/>')
    # panel 1: R on log y
    out.append(f'<text class="pt" x="0" y="{top1 - 16}">{esc(T["r_title"])}</text>')
    ry = lambda v: top1 + h1 - (math.log10(v) - 0) / (math.log10(max(1000, max(R) * 1.3))) * h1
    for v in (1, 10, 100, 1000):
        if v <= max(1000, max(R) * 1.3):
            y = ry(v)
            cls = "thr" if v == 100 else "base"
            out.append(f'<line class="{cls}" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}"/>')
            out.append(f'<text class="tk" x="{x0 - 8}" y="{y + 7:.1f}" text-anchor="end">{fmt_int(v)}x</text>')
    out.append(f'<path class="ln r" d="{path([(X(s), ry(max(r, 1))) for s, r in zip(steps, R)])}"/>')
    # panel 2: near-switch share F (MLP rows, a bend after them) and the placebo P (query rows, no bend)
    P = ex["P"]
    fl, fh = min(F + P) * 100, max(F + P) * 100
    lo, hi = 5 * math.floor(fl / 5), 5 * math.ceil(fh / 5)
    fy = lambda v: top2 + h2 - (v * 100 - lo) / (hi - lo) * h2
    out.append(f'<text class="pt" x="0" y="{top2 - 16}">{esc(T["f_title"])}</text>')
    for v in (lo, hi):
        y = fy(v / 100)
        out.append(f'<line class="base" x1="{x0}" x2="{x1}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text class="tk" x="{x0 - 8}" y="{y + 7:.1f}" text-anchor="end">{v}%</text>')
    out.append(f'<path class="ln p" d="{path([(X(s), fy(v)) for s, v in zip(steps, P)])}"/>')
    out.append(f'<path class="ln f" d="{path([(X(s), fy(v)) for s, v in zip(steps, F)])}"/>')
    # note at the moment that matters (Kasper #36006): the steepest raw fall of F, when it is not the birth stretch
    k = min(range(len(F) - 1), key=lambda i: F[i + 1] - F[i])
    if ex.get("B") is not None and k != ex["B"]:
        xm, ym = (X(steps[k]) + X(steps[k + 1])) / 2, fy((F[k] + F[k + 1]) / 2)
        out.append(f'<line class="note" x1="{xm - 10:.1f}" y1="{ym:.1f}" x2="{xm - 46:.1f}" y2="{ym:.1f}"/>')
        out.append(f'<text class="el sm halo" x="{xm - 52:.1f}" y="{ym - 4:.1f}" text-anchor="end">{esc(T["steep_1"])}</text>')
        out.append(f'<text class="el sm halo" x="{xm - 52:.1f}" y="{ym + 22:.1f}" text-anchor="end">{esc(T["steep_2"])}</text>')
    # end labels, pushed apart if they would overlap
    yf, yp = fy(F[-1]) + 8, fy(P[-1]) + 8
    if abs(yf - yp) < 26:
        yf, yp = (yf - 13, yp + 13) if yf <= yp else (yf + 13, yp - 13)
    out.append(f'<text class="el b blue" x="{x1 + 10}" y="{yf:.1f}">{esc(T["f_end"])}</text>')
    out.append(f'<text class="el" x="{x1 + 10}" y="{yp:.1f}">{esc(T["p_end"])}</text>')
    # x ticks
    yb = top2 + h2 + 30
    ticks = [t for t in (0, 10, 100, 1000, 10000) if X(max(steps)) - X(t) > 60] + [max(steps)]
    for s in ticks:
        out.append(f'<text class="tk" x="{X(s):.1f}" y="{yb}" text-anchor="middle">{fmt_step(s)}</text>')
    out.append(f'<text class="tk" x="{(x0 + x1) / 2:.1f}" y="{yb + 30}" text-anchor="middle">{esc(T["x_title"])}</text>')
    if ex.get("B") is not None:
        out.append(f'<text class="el b amb" x="{X(ex["t1"]) - 10:.1f}" y="{top1 + 24}" '
                   f'text-anchor="end">{esc(T["birth_label"])}</text>')
    out.append("</svg>")
    return "\n".join(out)



def ring_info(born, T):
    """The stretch that beat every other stretch in each run (Lumi #36372 L6): ring it and say what it is."""
    top_i = {s["series"]: max((i for i in range(1, len(s["gate"]["z"])) if i != s["B"] and s["gate"]["z"][i] is not None),
                              key=lambda i: -s["gate"]["z"][i]) for s in born}
    pairs = {(s["steps"][top_i[s["series"]]], s["steps"][top_i[s["series"]] + 1]) for s in born}
    note = None
    if len(pairs) == 1:
        a, b = next(iter(pairs))
        growth = all(max(range(1, len(s["R"]) - 1), key=lambda i: s["R"][i + 1] / s["R"][i]) == top_i[s["series"]]
                     for s in born)
        warm = a < WARMUP_END <= b
        why = " and ".join(w for w, ok in ((T["ring_growth"], growth), (T["ring_warm"], warm)) if ok)
        note = [T["ring_note"].format(t1=fmt_step(a), t2=fmt_step(b), why=(T["ring_where"] + why) if why else ""),
                T["ring_note2"]]
    return top_i, pairs, note


def strip_svg(an, T, W=1064):
    rows = [s for s in (next((p for p in an["pythia"] if p["series"] == f"pythia-seed{k}"), None) for k in range(4))
            if s is not None]
    if an.get("olmicro", {}).get("status") not in (None, "INCOMPLETE", "NO_BIRTH_YET"):
        rows.append(an["olmicro"])
    lab_w, end_w = 170, 200
    x0, x1 = lab_w, W - end_w
    born = [s for s in rows if s.get("status") == "BORN"]
    vals = [v for s in born for v in [-z for z in s["gate"]["z"] if z is not None]]
    vals += [2 * s["gate"]["q95"] for s in born]
    vmin, vmax = min(vals + [-2]), max(vals + [2])
    span = vmax - vmin
    vmin, vmax = vmin - 0.04 * span, vmax + 0.04 * span
    X = lambda v: x0 + (v - vmin) / (vmax - vmin) * (x1 - x0)
    top_i, pairs, note = ring_info(born, T)
    rh, top = 62, 52
    H = top + rh * len(rows) + 92 + (66 if note else 0)
    out = [f'<svg class="chart" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    out.append(f'<line class="base" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{top - 18}" y2="{top + rh * len(rows) + 8}"/>')
    for k, s in enumerate(rows):
        y = top + rh * k + 14
        lab = T["olmicro_label"] if s["series"] == "olmicro" else T["run_label"].format(seed=s["series"][-1])
        out.append(f'<text class="el{" b" if s["series"] == "olmicro" else ""}" x="0" y="{y + 8}">{esc(lab)}</text>')
        if s.get("status") == "PARTIAL" and s.get("t1") is not None:
            msg = T["partial_row"].format(t1=fmt_step(s["t1"]), t2=fmt_step(s["t2"]), n=s["n_scored"], N=len(s["grid"]))
            out.append(f'<text class="el sm halo" x="{x0}" y="{y + 8}">{esc(msg)}</text>')
            continue
        if s.get("status") != "BORN":
            out.append(f'<text class="el" x="{x0}" y="{y + 8}">{esc(T["status_words"].get(s.get("status"), s.get("status")))}</text>')
            continue
        g = s["gate"]
        for i, z in enumerate(g["z"]):
            if z is None or i == s["B"]:
                continue
            ring = note is not None and i == top_i[s["series"]]
            out.append(f'<circle class="oth{" ring" if ring else ""}" cx="{X(-z):.1f}" cy="{y:.1f}" r="{9 if ring else 7}"/>')
        need = 2 * g["q95"]
        out.append(f'<line class="need" x1="{X(need):.1f}" x2="{X(need):.1f}" y1="{y - 20}" y2="{y + 20}"/>')
        out.append(f'<circle class="birth" cx="{X(g["score"]):.1f}" cy="{y:.1f}" r="11"/>')
        word = T["pass_word"] if s.get("series_pass") else T["fail_word"]
        out.append(f'<text class="el b" x="{x1 + 24}" y="{y + 8}">{esc(word)}</text>')
        if s is born[0]:
            out.append(f'<text class="el sm b amb" x="{X(g["score"]):.1f}" y="{y - 28}" text-anchor="middle">{esc(T["birth_dot"])}</text>')
            if note:
                a, b = next(iter(pairs))
                out.append(f'<text class="el sm" x="{X(-g["z"][top_i[s["series"]]]):.1f}" y="{y - 28}" text-anchor="middle">'
                           f'{esc(T["ring_label"].format(t1=fmt_step(a), t2=fmt_step(b)))}</text>')

    yb = top + rh * len(rows) + 14
    out.append(f'<text class="tk" x="{x1:.1f}" y="{yb + 18}" text-anchor="end">{esc(T["right_axis"])}</text>')
    out.append(f'<text class="tk" x="{X(0):.1f}" y="{yb + 18}" text-anchor="middle">{esc(T["zero_label"])}</text>')
    out.append(f'<line class="need" x1="9" x2="9" y1="{yb + 38}" y2="{yb + 64}"/>')
    out.append(f'<text class="el sm" x="28" y="{yb + 58}">{esc(T["need_label"])}</text>')
    if note:
        out.append(f'<circle class="oth ring" cx="9" cy="{yb + 84}" r="9"/>')
        out.append(f'<text class="el sm" x="28" y="{yb + 91}">{esc(note[0])}</text>')
        out.append(f'<text class="el sm" x="28" y="{yb + 117}">{esc(note[1])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def bars_html(tok, ex, T):
    ts = [ex["t1"], ex["t2"]] + ([tok["end"]["step"]] if tok.get("end") else [])
    m = max(tok["size"][t] for t in ts)
    rows = []
    for t in ts:
        v, cls = tok["size"][t], ("pre" if t == ex["t1"] else "post")
        rows.append(f'<div class="brow"><span class="bst">{esc(T["step_word"])} {fmt_step(t)}</span>'
                    f'<span class="bar {cls}" style="width:{max(3, 125 * v / m):.0f}px"></span>'
                    f'<span class="bv {cls}">{fmt_x(v)}</span></div>')
    return "\n".join(rows)


def end_html(tok, T):
    e = tok.get("end")
    if not e:
        return ""
    rows = [f'<div class="exn">{esc(T["end_title"])}</div>']
    for lab, v, cls in ((T["end_tok"], e["F_tok"], "post"), (T["end_out"].format(n=e["n_out"]), e["F_out"], "post"),
                        (T["end_other"], e["F_other"], "pre")):
        rows.append(f'<div class="brow"><span class="bst">{esc(lab)}</span>'
                    f'<span class="bar {cls}" style="width:{140 * v / 0.6:.0f}px"></span>'
                    f'<span class="bv {cls}">{100 * v:.0f}%</span></div>')
    ctrl = T["end_ctrl"].format(a="%.0f%%" % (100 * e["P_tok"]), c="%.0f%%" % (100 * e["P_out"]), b="%.0f%%" % (100 * e["P_other"]))
    rows.append(f'<div class="exn sm">{esc(ctrl)}</div>')
    return "\n".join(rows)


def token_html(tok, T):
    out = []
    pieces = tok["pieces"]
    for i, p in enumerate(pieces):
        if i == tok["pos"]:
            word = T["newline_chip"] if p.strip() == "" and "\n" in p else p
            out.append(f'<mark>{esc(word)}</mark>' + ("\n" if "\n" in p else ""))
        elif p.strip() == "" and "\n" in p:
            out.append("" if i > 0 and "\n" in pieces[i - 1] else "\n")
        else:
            out.append(esc(p))
    return "".join(out).strip() + "…"


# ---------------------------------------------------------------- page
CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #fbfaf8; }
  body { width: 1200px; padding: 34px 44px 28px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
         color: #1d1d1f; -webkit-font-smoothing: antialiased; }
  .head { font-size: 38px; font-weight: 800; letter-spacing: -0.015em; line-height: 1.15; }
  .sub { font-size: 24px; color: #5a5d66; margin-top: 10px; line-height: 1.32; }
  .sub b { color: #1d1d1f; font-weight: 700; }
  .ansl { font-size: 25px; margin-top: 12px; line-height: 1.3; font-weight: 600; }
  .ansl em { font-style: normal; font-weight: 800; color: #a35a00; }
  .two { display: grid; grid-template-columns: 430px 1fr; gap: 18px; margin-top: 20px; }
  .card { background: #f1f1f3; border-radius: 24px; padding: 18px 22px 16px; margin-top: 18px; }
  .two .card { margin-top: 0; }
  .ct { font-size: 25px; font-weight: 800; letter-spacing: -0.01em; line-height: 1.2; }
  .cs { font-size: 22px; color: #5a5d66; margin-top: 6px; line-height: 1.3; }
  .who { display: flex; align-items: center; gap: 10px; margin-top: 14px; font-size: 22px; font-weight: 700; color: #4d5059; }
  .bubble { background: #fff; color: #1d1d1f; font-size: 25px; line-height: 1.4; padding: 14px 20px; border-radius: 20px;
            margin-top: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); white-space: pre-wrap; }
  .bubble mark { background: #fbe7a6; color: #1d1d1f; font-weight: 800; padding: 0 3px; border-radius: 5px; box-shadow: 0 0 0 2px #c26a00 inset; }
  .brow { display: grid; grid-template-columns: 175px auto auto; align-items: center; gap: 10px; justify-content: start; margin-top: 10px; }
  .bst { font-size: 22px; color: #4d5059; font-weight: 700; text-align: right; }
  .bar { display: inline-block; height: 26px; border-radius: 4px; }
  .bar.pre { background: #a9acb3; } .bar.post { background: #c26a00; }
  .bv { font-size: 25px; font-weight: 800; } .bv.pre { color: #5d6068; } .bv.post { color: #a35a00; }
  .exn { font-size: 21px; color: #5a5d66; margin-top: 12px; line-height: 1.3; }
  svg text { font-family: inherit; }
  .chart { display: block; margin-top: 10px; overflow: visible; }
  .pt { font-size: 23px; font-weight: 750; fill: #1d1d1f; }
  .el { font-size: 23px; fill: #4d5059; } .el.b { font-weight: 800; fill: #1d1d1f; } .el.sm { font-size: 21px; }
  .el.amb { fill: #a35a00; }
  .tk { font-size: 21px; fill: #6b6f78; }
  .base { stroke: #c9cbd1; stroke-width: 1; }
  .thr { stroke: #6b6f78; stroke-width: 1.5; stroke-dasharray: 6 5; }
  .band { fill: #fbe7a6; opacity: 0.85; }
  .ln { fill: none; stroke-width: 3.4; stroke-linejoin: round; stroke-linecap: round; }
  .ln.r { stroke: #c26a00; } .ln.f { stroke: #2b62c9; } .ln.p { stroke: #8b8e96; stroke-dasharray: 9 6; stroke-width: 3; }
  .exn.sm { font-size: 20px; margin-top: 8px; }
  .el.blue { fill: #2b62c9; }
  circle.oth { fill: #a9acb3; opacity: 0.75; }
  circle.oth.ring { fill: #f1f1f3; stroke: #5d6068; stroke-width: 3.5; opacity: 1; }
  circle.birth { fill: #c26a00; stroke: #f1f1f3; stroke-width: 3; }
  .need { stroke: #1d1d1f; stroke-width: 3; }
  .note { stroke: #6b6f78; stroke-width: 1.5; }
  .halo { paint-order: stroke; stroke: #f1f1f3; stroke-width: 6px; stroke-linejoin: round; }
  .foot { display: flex; justify-content: space-between; border-top: 1px solid #e3e3e6; margin-top: 16px; padding-top: 12px; font-size: 20px; color: #7a7d86; gap: 20px; }
  .foot b { color: #1d1d1f; font-weight: 700; white-space: nowrap; }
"""

ROBOT = ('<svg width="34" height="34" viewBox="0 0 34 34"><line x1="17" y1="2" x2="17" y2="7" stroke="#1d1d1f" stroke-width="2"/>'
         '<circle cx="17" cy="3" r="2.5" fill="#e8734a"/><rect x="3" y="7" width="28" height="24" rx="7" fill="#fff" stroke="#1d1d1f" stroke-width="2"/>'
         '<rect x="7" y="11" width="20" height="15" rx="4" fill="#243447"/><circle cx="13" cy="18" r="3" fill="#7fd3f7"/>'
         '<circle cx="21" cy="18" r="3" fill="#7fd3f7"/></svg>')


class Keep(dict):
    """format_map helper: placeholders this template layer does not fill stay for the next layer."""

    def __missing__(self, k):
        return "{" + k + "}"


def alt_text(an, ex, tok, f, tl, TT, born):
    """figure1_alt for the post's front matter: every run-specific word comes from the files."""
    out = [f"Figure 1. {tl}. {f(TT['answer_word'])} {f(TT['answer'])}"]
    if tok:
        text = "".join(tok["pieces"][: tok["pos"]]).replace("\n", " ").strip()
        marked = TT["newline_chip"] if tok["pieces"][tok["pos"]].strip() == "" else tok["pieces"][tok["pos"]].strip()
        sz = tok["size"]
        steps = sorted(sz)
        out.append(f"Left: Pythia-160M (training run with seed {ex['series'][-1]}) reads one of our test texts, "
                   f"'{text}', and the {marked} after it is marked. Its largest number is "
                   + ", ".join(f"{fmt_x(sz[t])} the typical number at step {t:,}" for t in steps) + ".")
        e = tok.get("end")
        if e:
            out.append(f"At step {e['step']:,}, {100 * e['F_tok']:.0f}% of the MLP inputs on this token sit near the "
                       f"switching point, and {100 * e['F_out']:.0f}% on all {e['n_out']} tokens with a giant number, against "
                       f"{100 * e['F_other']:.0f}% on other tokens (no-bend control: {100 * e['P_tok']:.0f}%, "
                       f"{100 * e['P_out']:.0f}% and {100 * e['P_other']:.0f}%).")
    out.append(f"Right: over training, the largest number passes 100 times typical between steps {ex['t1']:,} and "
               f"{ex['t2']:,} (shaded). The share of MLP inputs near a switching point falls from "
               f"{100 * ex['F'][0]:.0f}% to {100 * min(ex['F']):.0f}% just after the birth and ends at "
               f"{100 * ex['F'][-1]:.0f}%; the no-bend control falls too.")
    out.append(f"Bottom: for each of {len(born)} Pythia runs, dots show how much more each stretch's share fell than the "
               "loss change predicts. The birth stretch sits among the ordinary stretches and far left of the bar "
               "needed to pass in every run.")
    note = ring_info(born, TT)[2]
    if note:
        out.append(f"In every run the highest-scoring stretch is steps {note[0].split('steps ', 1)[1]} "
                   f"That stretch is ringed, and {note[1][0].lower() + note[1][1:]}")
    return " ".join(out)


def build(an, ex, tok, T, sources):
    st = an["verdict"]["status"]
    TT = {**T["common"], **T[st]}
    v = an["verdict"]
    born = [p for p in an["pythia"] if p.get("status") == "BORN"]
    n_near = sum(bool(p.get("near_miss")) for p in born)
    if st == "UNCONFIRMED" and (n_near != len(born) or any(p["gate"]["score"] >= p["gate"]["q95"] for p in born)):
        die("UNCONFIRMED answer assumes every born seed is a near miss far below its bar (-z_B < q95)")
    fill = {"pass": v.get("pass"), "valid": v.get("valid"), "n_near": n_near, "n_born": len(born), "n_scored": v.get("n_scored"), "t1": fmt_step(ex.get("t1", 0)),
            "t2": fmt_step(ex.get("t2", 0)), "seed": ex["series"][-1]}
    if tok:
        fill.update({"x1": fmt_x(tok["size"][ex["t1"]]), "x2": fmt_x(tok["size"][ex["t2"]]), "layer": tok["layer"] + 1,
                     "end_step": fmt_step(tok["end"]["step"]) if tok.get("end") else ""})
    f = lambda s: s.format_map(Keep(fill))
    tl = f(TT["head"])
    parts = [f'<div class="head">{esc(tl)}</div>', f'<div class="sub">{f(TT["sub"])}</div>',
             f'<div class="ansl"><em>{esc(f(TT["answer_word"]))}</em> {esc(f(TT["answer"]))}</div>',
             '<div class="two">']
    parts.append(f'<div class="card"><div class="ct">{esc(f(TT["ex_title"]))}</div><div class="cs">{esc(f(TT["ex_sub"]))}</div>')
    if tok:
        parts.append(f'<div class="who">{ROBOT}<span>{esc(f(TT["who"]))}</span></div>')
        parts.append(f'<div class="bubble">{token_html(tok, TT)}</div>')
        parts.append(f'<div class="exn">{esc(f(TT["bars_title"]))}</div>')
        parts.append(bars_html(tok, ex, TT))
        parts.append(end_html(tok, {k: f(x) for k, x in TT.items() if isinstance(x, str)}))
    parts.append("</div>")
    parts.append(f'<div class="card"><div class="ct">{esc(f(TT["curves_title"]))}</div>{curves_svg(ex, {k: f(x) for k, x in TT.items() if isinstance(x, str)})}</div>')
    parts.append("</div>")
    parts.append(f'<div class="card"><div class="ct">{esc(f(TT["strip_title"]))}</div><div class="cs">{esc(f(TT["strip_sub"]))}</div>'
                 f'{strip_svg(an, TT)}</div>')
    parts.append(f'<div class="foot"><span>{esc(f(TT["source"]))}</span><b>athanorscience.com</b></div>')
    body = "\n".join(parts)
    alt = alt_text(an, ex, tok, f, tl, TT, born)
    return alt, f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {esc(tl)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!--
Built by figure1/gen.py from kran-research projects/massive-activation-birth (branch swarm/theory-1202-massive-activation).
  sources  {json.dumps(sources)}
  example  {json.dumps({"series": ex["series"], "t1": ex.get("t1"), "t2": ex.get("t2"), "token": {k: tok[k] for k in ("seq", "pos", "dim", "layer", "token")} if tok else None})}
-->
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--text", default=str(HERE / "text.json"))
    a = ap.parse_args()
    T = json.loads(Path(a.text).read_text())
    proj = Path(os.environ.get("PROJ", HERE.parent))
    an, ex, tok = load_real(proj)
    sources = {"analysis": "results/analysis.json",
               "steps": [f"data/{ex['series']}/step{t}.npz" for t in (tok["size"] if tok else [])],
               "batch": "data/batch.json"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    alt, page = build(an, ex, tok, T, sources)
    Path(a.out).write_text(page)
    (HERE / "alt.txt").write_text(alt + "\n")
    print(json.dumps({"status": an["verdict"]["status"], "series": ex["series"], "t1": ex.get("t1"), "t2": ex.get("t2"),
                      "token": {k: tok[k] for k in ("seq", "pos", "layer")} if tok else None,
                      "size": tok["size"] if tok else None}, default=str))


if __name__ == "__main__":
    main()
