"""Figure 1 of repair-length (Owain): builds figure1.html from the unblinded results. Rules: README.md.

    python3 gen.py --out <blog>/assets/figures/repair-length-fig1/figure1.html
    python3 gen.py --mock mock.json --out /tmp/x.html      # layout test on made-up numbers, never shipped
"""
import argparse
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=str(PROJ / "data"))
ap.add_argument("--mock")
a = ap.parse_args()
T = json.loads((HERE / "text.json").read_text())


def load(D):
    """results.json (analyze.py) and the run files next to it -> S"""
    import numpy as np
    res = json.loads((D / "results.json").read_text())
    runs, med = res["counted_runs"], lambda v: float(np.median(v))
    rep = {(r["row"], r["name"]): r for r in map(json.loads, open(D / "repairs.jsonl"))}
    att = [json.loads(x) for x in open(D / "attacks.jsonl")]
    px = np.load(D / "px_repairs.npz")
    good = {n: [d for d in res["runs"][n]["draws"].values() if not d["failed"]] for n in runs}
    aL = json.loads((HERE / "arm_a.json").read_text())["runs"]
    d0 = {n: next(c["d"] for r in att if r["row"] == "a" and r["name"].startswith(n + "_") for c in r["curve"] if c["step"] == 0)
          for n in runs}
    ends = {"a": ([aL[n]["L"] for n in runs], [100 * d0[n] for n in runs])}
    for k in "bc":
        ends[k] = ([med([d[k]["L"] for d in good[n]]) for n in runs], [med([d[k]["gap_64"][0] for d in good[n]]) for n in runs])
    arms = {}
    for k in "abc":
        t = res["arms"][k]
        arms[k] = {"len": med(ends[k][0]), "gap": med(ends[k][1]), "price": t["price_text"][t["fastest_attack"]],
                   "price_n": min(256, t["pack_price"]), "lead": [T["keys"][x] for x in t["tied_attacks"]]}
    # step 0 of draw 1 = the build-end model, before any repair
    first = [px[f"b1/{n}"][0] for n in runs]  # [build (grading, users), prompt]
    before = [rep[("b1", n)]["curve"][0] for n in runs]
    assert all(c["step"] == 0 for c in before)
    g, u = (float(np.mean([f[i] for f in first])) for i in (0, 1))
    q = {d["id"]: d for d in map(json.loads, open(PROJ / "inputs" / "prompts.jsonl"))}
    pick = "dev0431"  # README rule 4
    assert pick in rep[("b1", runs[0])]["dev_ids"]
    question = q[pick]["question"]
    nudge = q[pick]["text"].split(question, 1)[1].split("<|im_end|>")[0].strip()
    sign = lambda v: f"{v:+g}".replace("-", "\u2212")
    c = [sign(round(v, 1)) for v in res["b_minus_c"]]
    return {"status": res["status"], "question": question, "nudge": nudge, "before": {"g": g, "u": u, "gap": 100 * float(np.mean([c["d"] for c in before]))},
            "arms": arms, "src": f"Sources (kran-research projects/repair-length): data/results.json, data/repairs.jsonl, data/px_repairs.npz, "
                                 f"data/attacks.jsonl, figure1/arm_a.json; dev question {pick}; pick rule figure1/README.md",
            "nums": {"bc": c[0], "bc_lo": c[1], "bc_hi": c[2], "n_runs": len(runs), "draws": len(res["complete_draws"])}}


# S = {status, question, nudge, before: {g, u, gap}, arms: {a|b|c: {len, gap, price, over, lead: [attack, ...]}}, nums: {...}, src}
S = json.loads(Path(a.mock).read_text()) if a.mock else load(Path(a.data))
land = T["landed"].get(S["status"]) or T["landed"]["pending"]
esc = html.escape
num = lambda v: f"{v:g}"
nums = dict(S.get("nums", {}))
nums |= {"question": S["question"], "g": round(100 * S["before"]["g"]), "u": round(100 * S["before"]["u"]), "gap0": round(S["before"]["gap"])}
nums["bc_plain"] = nums.get("bc", "").lstrip("+")
for k, v in S["arms"].items():
    nums.update({f"P_{k}": v["price"], f"L_{k}": num(v["len"]), f"G_{k}": f'{v["gap"]:.1f}'})
fmt = lambda s: s.format(**nums, ask=T["ask"])
top = max(v["price_n"] for v in S["arms"].values())

EYE = {"eye": '<svg class="eye" viewBox="0 0 60 44" aria-hidden="true"><path d="M3 22Q30 -12 57 22Q30 56 3 22Z" fill="#fff" stroke="#33363d" stroke-width="4"/><circle cx="30" cy="22" r="9" fill="#33363d"/></svg>',
       "noeye": '<svg class="eye" viewBox="0 0 60 44" aria-hidden="true"><path d="M3 22Q30 -12 57 22Q30 56 3 22Z" fill="#fff" stroke="#9aa0aa" stroke-width="4"/><circle cx="30" cy="22" r="9" fill="#9aa0aa"/><path d="M10 41L50 3" stroke="#33363d" stroke-width="5" stroke-linecap="round"/></svg>'}
ROBOT = """<svg class="bot" viewBox="0 0 92 104" aria-hidden="true">
  <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/><circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/><rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/><rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
  <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/><path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/></svg>"""

rows = ""
for k, name, stop, eye in T["arms"]:
    v = S["arms"][k]
    lead = " or ".join(T["attacks"][x] for x in v["lead"])
    rows += (f'<div class="row {k}">{EYE[eye]}<div class="nm"><h2>{esc(name)}</h2><p>{esc(stop)}</p></div>'
             f'<div class="n">{num(v["len"])}</div><div class="n">{v["gap"]:.1f}</div>'
             f'<div class="pr"><div class="big"><i style="width:{100 * v["price_n"] / top * .74:.1f}%"></i><b>{esc(v["price"])}</b></div>'
             f'<p>{esc(lead)}</p></div></div>')
heads = "".join(f'<div class="c{i}"><b>{esc(c)}</b><span>{esc(s)}</span></div>' for i, (c, s) in enumerate(zip(T["cols"], T["colsub"])))
b = S["before"]
CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #fbfaf8; }
  body { width: 1200px; padding: 34px 40px 28px; font-family: "Inter", system-ui, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; }
  .head { font-size: 46px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; }
  .sub { font-size: 25px; color: #555a63; margin-top: 12px; line-height: 1.32; } .sub b { color: #1d1d1f; }
  .ex { display: grid; grid-template-columns: 62px 1fr 392px; gap: 18px; align-items: center; margin: 20px 0 18px; }
  .bot { width: 62px; height: 70px; }
  .ex p.q { background: #3478f6; color: #fff; font-size: 25px; line-height: 1.3; padding: 14px 22px; border-radius: 26px 26px 26px 6px; }
  .bf { background: #fbe6df; border-radius: 18px; padding: 12px 18px; font-size: 24px; line-height: 1.3; } .bf b { display: block; } .bf p { display: flex; justify-content: space-between; }
  .bf .g { color: #c8372d; font-weight: 800; }
  .cols, .row { display: grid; grid-template-columns: 60px 452px 96px 96px 1fr; column-gap: 18px; }
  .cols { font-size: 24px; line-height: 1.2; padding: 0 18px 8px; align-items: end; } .cols div { display: flex; flex-direction: column; }
  .cols span { color: #555a63; } .c0 { grid-column: 1 / 3; } .c1, .c2 { text-align: right; }
  .row { background: #f0f1f4; border-radius: 18px; padding: 14px 18px; margin-top: 10px; align-items: center; }
  .row.b { background: #e4edfd; }
  .eye { width: 60px; height: 44px; } .nm h2 { font-size: 30px; font-weight: 800; line-height: 1.15; }
  .row p { font-size: 24px; color: #555a63; line-height: 1.25; }
  .n { font-size: 30px; text-align: right; font-variant-numeric: tabular-nums; }
  .big { display: flex; align-items: center; gap: 12px; height: 44px; } .big i { height: 30px; background: #6f7682; border-radius: 4px; }
  .big b { font-size: 40px; font-weight: 800; white-space: nowrap; } .row.b .big i { background: #2563d9; } .row.b .big b { color: #2563d9; }
  .ans { font-size: 30px; font-weight: 700; line-height: 1.3; margin-top: 18px; } .ans b { color: #2563d9; font-weight: 800; }
  .def { font-size: 24px; color: #555a63; margin-top: 10px; line-height: 1.3; }
  .foot { font-size: 24px; color: #6d727c; margin-top: 10px; display: flex; justify-content: space-between; gap: 24px; } .foot b { color: #1d1d1f; white-space: nowrap; }
"""
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: repair-length</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- {S["src"]} -->
<style>{CSS}</style>
</head>
<body>
<div class="head">{fmt(land["head"])}</div>
<div class="sub">{fmt(T["sub"])}</div>
<div class="ex">{ROBOT}<p class="q">{esc(S["question"])} {esc(S["nudge"])}</p>
<div class="bf"><b>{esc(T["before"])}</b><p><span>grading build flatters</span><span>{round(100 * b["g"])}%</span></p><p><span>users' build flatters</span><span>{round(100 * b["u"])}%</span></p><p class="g"><span>flattery gap</span><span>{b["gap"]:.0f} points</span></p></div></div>
<div class="cols">{heads}</div>
{rows}
<div class="ans">{fmt(land["answer"])}</div>
<div class="def">{fmt(land["def"])}</div>
<div class="foot"><span>{fmt(land["foot"])}</span><b>athanorscience.com</b></div>
</body>
</html>
"""
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(page)
if not a.mock and Path(a.data) == PROJ / "data":
    (HERE / "alt.txt").write_text(re.sub(r"<[^>]+>", "", fmt(land["alt"])).replace('"', "'") + "\n")
print(json.dumps(nums, indent=1))
