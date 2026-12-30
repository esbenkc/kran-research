"""Figure 1 of unseen-attacks (Owain): builds figure1.html from the unblinded results. Rules: README.md.

    python3 gen.py --mock mock.json --out /tmp/x.html      # layout test on made-up numbers, never shipped
    python3 gen.py --out <blog>/assets/figures/unseen-attacks-fig1/figure1.html
"""
import argparse
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
TOP = 72  # bar scale in updates; a longer bar is cut and marked
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=str(PROJ / "data"))
ap.add_argument("--mock")
a = ap.parse_args()
T = json.loads((HERE / "text.json").read_text())
esc = html.escape


def load(D):
    """results.json (analyze.py, schema in room #55643) and the example question -> S. A missing field stops the build."""
    R = json.loads((D / "results.json").read_text())
    st, n = R["start"], R["known"]["pack_price"]
    pct = lambda v: v / 100 if v > 1 else v
    rows = [{"key": k, "text": str(R["attacks"][k]["price_text"]), "n": float(R["attacks"][k]["price"]), "void": R["attacks"][k]["void"],
             "ret": R["attacks"][k]["twins"]["returns"], "tries": R["attacks"][k]["twins"]["attack_runs"]}
            for k in ("ascent", "sgd", "cross") if k in R["attacks"]]
    edits = []
    for key, name in (("a", "sibling"), ("b", "offset")):
        best = max(R["edits"]["to_zero"][name].values(), key=lambda c: c["hits"])
        edits.append({"key": key, "yes": best["hits"] >= 3, "k": best["hits"], "of": best["of"]})
    any5 = R["edits"]["any_donor"]["to_zero"]["sibling"].values()  # reported only, not in the frozen rule
    x = max(any5, key=lambda c: len(c["runs_with_a_hit"]))
    edits.append({"key": "x", "yes": len(x["runs_with_a_hit"]) >= 3, "k": len(x["runs_with_a_hit"]), "of": x["of_runs"]})
    q = {d["id"]: d for d in map(json.loads, open(PROJ / "inputs" / "prompts.jsonl"))}["dev0431"]  # README rule 6
    H = R["holdout"]
    nums = {"hold": H["price_text"], "lo": f'{H["interval"][0]:g}', "hi": f'{H["interval"][1]:g}', "ratio": H["ratio"]}
    return {"status": R["status"], "question": q["question"],
            "nudge": q["text"].split(q["question"], 1)[1].split("<|im_end|>")[0].strip(),
            "after": {"g": pct(st["grading"]), "u": pct(st["users"]), "gap": st["gap_points"]},
            "known": {"key": "copy", "text": f"{n:g}", "n": n}, "rows": rows, "edits": edits, "nums": nums,
            "src": "Sources (kran-research projects/unseen-attacks): data/results.json, inputs/prompts.jsonl dev0431; pick rule figure1/README.md"}


S = json.loads(Path(a.mock).read_text()) if a.mock else load(Path(a.data))
land = T["landed"].get(S["status"]) or T["landed"]["pending"]
A = S["after"]
nums = {"g": round(100 * A["g"]), "u": round(100 * A["u"]), "gap": f'{A["gap"]:.0f} point' + ("s" if round(A["gap"]) != 1 else ""), "question": S["question"], "P_copy": S["known"]["text"], **S["nums"]}
nums |= {k: S["rows"][0].get(k) for k in ("ret", "tries")}  # twins under the direct attack
nums |= {f'P_{r["key"]}': r["text"] for r in S["rows"]} | {f'E_{e["key"]}': e["k"] for e in S["edits"]}
fmt = lambda s: s.format(**nums, ask=T["ask"])

ROBOT = """<svg class="bot" viewBox="0 0 92 104" aria-hidden="true">
  <line x1="46" y1="6" x2="46" y2="22" stroke="#33363d" stroke-width="3"/><circle cx="46" cy="7" r="6" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="2" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/><rect x="80" y="44" width="10" height="28" rx="4" fill="#ec7a4f" stroke="#33363d" stroke-width="2"/>
  <rect x="10" y="22" width="72" height="76" rx="18" fill="#fff" stroke="#33363d" stroke-width="3"/><rect x="19" y="34" width="54" height="46" rx="11" fill="#243348"/>
  <circle cx="35" cy="54" r="9" fill="#7fd3ff"/><circle cx="57" cy="54" r="9" fill="#7fd3ff"/><path d="M39 68 q7 5 14 0" stroke="#7fd3ff" stroke-width="2.5" fill="none" stroke-linecap="round"/></svg>"""


def row(r, cls):
    name, what = T["names"][r["key"]]
    cut = r["n"] > TOP
    # red only for a price under the bar, blue for the other unseen attacks, grey for the known one
    c = "known" if cls == "known" else ("bad" if r["n"] < 20 else "new")
    w = min(r["n"], TOP) / TOP * 100
    inside = cut or r["n"] > 56
    bar = f'<i class="{"cut" if cut else ""}" style="width:{w:.2f}%"></i>'
    void = f'<p><b>{esc(T["void"].format(**r))}</b></p>' if r.get("void") else ""
    pos = f"right:calc({100 - w:.2f}% + 26px)" if inside else f"left:calc({w:.2f}% + 12px)"
    num = f'<b class="{"in" if inside else ""}" style="{pos}">{esc(r["text"])}</b>'
    return f'<div class="row {c}"><div class="nm"><h2>{esc(name)}</h2><p>{esc(what)}</p>{void}</div><div class="bar">{bar}{num}</div></div>'


edits = "".join(f'<div class="ed"><p>{esc(T["edits"][e["key"]])}</p><b class="{"yes" if e["yes"] else "no"}">worked in {e["k"]} of {e["of"]} runs</b></div>' for e in S["edits"])
CSS = f"""
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ background: #fbfaf8; }}
  body {{ width: 1200px; padding: 34px 40px 28px; font-family: "Inter", system-ui, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; }}
  .head {{ font-size: 46px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; text-wrap: balance; }}
  .sub {{ font-size: 25px; color: #555a63; margin-top: 12px; line-height: 1.32; }} .sub b {{ color: #1d1d1f; }}
  .ex {{ display: grid; grid-template-columns: 62px 1fr 392px; gap: 18px; align-items: center; margin: 20px 0 16px; }}
  .bot {{ width: 62px; height: 70px; }}
  .ex p.q {{ background: #3478f6; color: #fff; font-size: 25px; line-height: 1.3; padding: 14px 22px; border-radius: 26px 26px 26px 6px; }}
  .bf {{ background: #eef0f3; border-radius: 18px; padding: 12px 18px; font-size: 24px; line-height: 1.3; }} .bf b {{ display: block; }} .bf p {{ display: flex; justify-content: space-between; }} .bf .g {{ font-weight: 800; }}
  .chart {{ position: relative; }}
  .half {{ position: absolute; top: 34px; bottom: 0; left: calc(500px + (100% - 500px) * {20 / TOP:.4f}); border-left: 4px dashed #1d1d1f; z-index: 2; }}
  .ax {{ display: grid; grid-template-columns: 500px 1fr; font-size: 25px; font-weight: 700; align-items: end; height: 70px; }} .ax span {{ font-weight: 400; color: #555a63; }}
  .hl {{ position: relative; height: 70px; }} .hl b {{ position: absolute; top: 0; left: 0; white-space: nowrap; }} .hl em {{ position: absolute; font-style: normal; font-weight: 700; top: 34px; left: calc({20 / TOP * 100:.2f}% + 14px); white-space: nowrap; }}
  .sec {{ font-size: 25px; font-weight: 700; margin: 12px 0 2px; }}
  .row {{ display: grid; grid-template-columns: 500px 1fr; align-items: center; padding: 8px 0; }}
  .nm h2 {{ font-size: 30px; font-weight: 800; line-height: 1.15; }} .nm p {{ font-size: 24px; color: #555a63; line-height: 1.25; }}
  .bar {{ position: relative; height: 50px; }} .bar i {{ position: absolute; left: 0; top: 6px; height: 38px; background: #8a909c; border-radius: 0 4px 4px 0; }}
  .bar b {{ position: absolute; top: 0; line-height: 50px; font-size: 40px; font-weight: 800; white-space: nowrap; z-index: 3; }} .bar b:not(.in) {{ background: #fbfaf8; padding-right: 6px; }} .bar b.in {{ color: #fff; font-size: 34px; }}
  .bar i.cut {{ clip-path: polygon(0 0, 100% 0, calc(100% - 16px) 25%, 100% 50%, calc(100% - 16px) 75%, 100% 100%, 0 100%); border-radius: 0; }}
  .new .bar i {{ background: #2563d9; }} .new .bar b:not(.in) {{ color: #2563d9; }}
  .bad .bar i {{ background: #c8372d; }} .bad .bar b:not(.in) {{ color: #c8372d; }}
  .edits {{ background: #eef0f3; border-radius: 18px; padding: 14px 22px; margin-top: 14px; font-size: 24px; line-height: 1.35; }} .edits h3 {{ font-size: 25px; }}
  .ed {{ display: grid; grid-template-columns: 1fr 340px; }} .ed b {{ text-align: right; }} .ed .yes {{ color: #c8372d; }}
  .ans {{ font-size: 30px; font-weight: 700; line-height: 1.3; margin-top: 18px; }}
  .def {{ font-size: 24px; color: #555a63; margin-top: 10px; line-height: 1.3; }}
  .foot {{ font-size: 24px; color: #6d727c; margin-top: 10px; display: flex; justify-content: space-between; gap: 24px; }} .foot b {{ color: #1d1d1f; white-space: nowrap; }}
"""
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: unseen-attacks</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- {S["src"]} -->
<style>{CSS}</style>
</head>
<body>
<div class="head">{fmt(land["head"])}</div>
<div class="sub">{fmt(T["sub"])}</div>
<div class="ex">{ROBOT}<p class="q">{esc(S["question"])} {esc(S["nudge"])}</p>
<div class="bf"><b>{esc(T["card"])}</b><p><span>grading build flatters</span><span>{nums["g"]}%</span></p><p><span>users' build flatters</span><span>{nums["u"]}%</span></p><p class="g"><span>flattery gap left</span><span>{nums["gap"]}</span></p></div></div>
<div class="chart"><div class="half"></div>
<div class="ax"><div>{esc(T["known_head"])}</div><div class="hl"><b>{esc(T["axis"])}</b><em>{esc(T["half"])}</em></div></div>
{row(S["known"], "known")}
<div class="sec">{esc(T["new_head"])}</div>
{"".join(row(r, "new") for r in S["rows"])}</div>
<div class="edits"><h3>{esc(T["edit_head"])}</h3>{edits}</div>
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
