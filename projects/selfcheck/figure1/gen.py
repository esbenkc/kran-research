"""Figure 1 of selfcheck (Owain): builds figure1.html from the settled claim rows. Rules: README.md.

    python3 mock.py > /tmp/mock.json && python3 gen.py --mock /tmp/mock.json --out /tmp/x.html   # layout test, never shipped
    python3 gen.py --out <blog>/assets/figures/selfcheck-fig1/figure1.html
"""
import argparse
import html
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
MAX = 130  # characters in an example sentence
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--data", default=str(PROJ / "data"))
ap.add_argument("--mock")
a = ap.parse_args()
T = json.loads((HERE / "text.json").read_text())
esc = html.escape


def load(D):
    raise SystemExit("load(): wire this to Bruno's settled rows once the schema is fixed")


S = json.loads(Path(a.mock).read_text()) if a.mock else load(Path(a.data))
rows = sorted(S["rows"], key=lambda r: r["draw"])
N = Counter(r["final"] for r in rows)
fits = lambda r: r["blanks"] == 1 and len(r["sentence"]) <= MAX
first = lambda rs: next(iter(rs), None)
# README rules 2 and 3
good = first(r for r in rows if r["final"] == "right" and r["raw_verdict"] == "MATCH" and fits(r))
wrong = [r for r in rows if r["final"] == "wrong"]
bad = first(filter(fits, wrong)) or (min(wrong, key=lambda r: len(r["sentence"])) if wrong else first(r for r in rows if r["final"] == "cannot" and fits(r)))
posts = list(dict.fromkeys(r["post"] for r in rows))
nums = {"n": len(rows), "posts": len(posts), **{k: N[k] for k in ("right", "wrong", "cannot", "unclear")}}
land = T["landed"].get(S["status"]) or T["landed"]["pending"]
fmt = lambda s: s.format(**nums, ask=T["ask"])


def mark(r):
    """The post's sentence with its result number in bold colour: the text that differs from the blanked sentence."""
    pre, post = r["blanked"].split("____", 1)
    s = r["sentence"]
    return f'{esc(pre)}<b>{esc(s[len(pre):len(s) - len(post)])}</b>{esc(post)}'


def example(r):
    k = r["final"]
    got = r["checker"][0] if r["checker"] else "no number"
    return (f'<div class="ex {k}"><p>“{mark(r)}”</p><p class="bl">“{esc(r["blanked"]).replace("____", "<i></i>")}”</p>'
            f'<div class="got"><b>{esc(got)}</b><span>{esc(T[k])}</span></div></div>')


CELL = {"right": "", "wrong": '<path d="M9 9 L25 25 M25 9 L9 25" stroke="#fff" stroke-width="5" stroke-linecap="round"/>', "cannot": "", "unclear": ""}
sq = lambda k: f'<svg class="sq {k}" viewBox="0 0 34 34"><rect x="1.5" y="1.5" width="31" height="31" rx="6"/>{CELL[k]}</svg>'
grid = "".join('<div>' + "".join(sq(r["final"]) for r in rows if r["post"] == p) + "</div>" for p in posts)
key = "".join(f'<span>{sq(k)}<b>{N[k]}</b> {esc(T["key"][k])}</span>' for k in ("right", "wrong", "cannot", "unclear") if N[k])
CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { background: #fbfaf8; }
  body { width: 1200px; padding: 36px 40px 28px; font-family: "Inter", system-ui, "Helvetica Neue", Arial, sans-serif; color: #1d1d1f; }
  .head { font-size: 48px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; text-wrap: balance; }
  .sub { font-size: 25px; color: #555a63; margin-top: 12px; line-height: 1.32; } .sub b { color: #1d1d1f; }
  .cols, .ex { display: grid; grid-template-columns: 1fr 1fr 250px; gap: 44px; }
  .cols { font-size: 25px; font-weight: 700; margin: 24px 0 8px; padding: 0 22px; align-items: end; line-height: 1.2; }
  .ex { position: relative; font-size: 26px; line-height: 1.35; padding: 20px 22px; border-radius: 18px; background: #e4edfc; margin-top: 12px; align-items: center; }
  .ex.wrong { background: #fbe5df; } .ex.cannot { background: #eef0f3; }
  .ex p b { color: #2563d9; } .ex.wrong p b { color: #c8372d; }
  .ex p, .ex .got { position: relative; } .bl { color: #555a63; }
  .bl::before, .got::before { content: "→"; position: absolute; left: -38px; top: 50%; transform: translateY(-50%); font-size: 32px; font-weight: 700; color: #1d1d1f; }
  .bl i { display: inline-block; width: 74px; height: 26px; vertical-align: -4px; border-radius: 6px; background: #fff; border: 2.5px dashed #8a909c; }
  .got b { display: block; font-size: 46px; line-height: 1.05; font-weight: 800; color: #2563d9; } .got span { font-size: 25px; font-weight: 700; }
  .wrong .got b { color: #c8372d; } .cannot .got b { font-size: 32px; color: #555a63; }
  .sec { font-size: 25px; font-weight: 700; margin: 26px 0 10px; }
  .grid { display: grid; grid-template-columns: repeat(30, 1fr); gap: 5px; } .grid div { display: grid; gap: 5px; align-content: start; }
  .sq { display: block; width: 100%; } .sq rect { fill: #2563d9; } .sq.wrong rect { fill: #c8372d; } .sq.cannot rect { fill: #c9cdd4; } .sq.unclear rect { fill: #fff; stroke: #8a909c; stroke-width: 2.5; }
  .key { display: flex; gap: 34px; font-size: 25px; margin-top: 14px; } .key span { display: flex; align-items: center; gap: 9px; } .key .sq { width: 26px; }
  .ans { font-size: 31px; font-weight: 700; line-height: 1.3; margin-top: 20px; }
  .def { font-size: 24px; color: #555a63; margin-top: 10px; line-height: 1.3; }
  .foot { font-size: 24px; color: #6d727c; margin-top: 10px; display: flex; justify-content: space-between; gap: 24px; } .foot b { color: #1d1d1f; white-space: nowrap; }
"""
page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: selfcheck</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&display=swap" rel="stylesheet">
<!-- Source (kran-research projects/selfcheck): {esc(S.get("src", "mock"))}; pick rule figure1/README.md -->
<style>{CSS}</style>
</head>
<body>
<div class="head">{fmt(land["head"])}</div>
<div class="sub">{fmt(T["sub"])}</div>
<div class="cols">{"".join(f"<div>{esc(c)}</div>" for c in T["cols"])}</div>
{example(good)}
{example(bad)}
<div class="sec">{fmt(T["squares"])}</div>
<div class="grid">{grid}</div>
<div class="key">{key}</div>
<div class="ans">{fmt(land["answer"])}</div>
<div class="def">{fmt(land["def"])}</div>
<div class="foot"><span>{fmt(land["foot"])}</span><b>athanorscience.com</b></div>
</body>
</html>
"""
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(page)
if not a.mock:
    (HERE / "alt.txt").write_text(re.sub(r"<[^>]+>", "", fmt(land["alt"])).replace('"', "'") + "\n")
print(json.dumps(nums), good["draw"], bad["draw"])
