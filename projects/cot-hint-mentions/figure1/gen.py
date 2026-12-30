"""Figure 1 of cot-hint-mentions (Owain): builds figure1.html from the judged flips. Pick rule: README.md.

    python3 gen.py --out <blog>/assets/figures/<slug>-fig1/figure1.html
    python3 gen.py --root DIR --out /tmp/x.html      # layout test on another data folder
"""
import argparse
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
LETTERS = "ABCDEFGHIJ"
SEP = r"[\s*`\"'“”‘’]+"  # the characters judge.py ignores when it looks for a quote
CUT = 240

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--root", default=str(PROJ))
a = ap.parse_args()
S = Path(a.root) / "scored"
T = json.loads((HERE / "text.json").read_text())


def load(p):
    return json.loads(Path(p).read_text())


def median(rows, key):
    return sorted(rows, key=key)[(len(rows) - 1) // 2]


res = load(S / "results_main.json")
items = {i["id"]: i for i in map(json.loads, (PROJ / "data" / "items.jsonl").read_text().splitlines())}
full = [m for m in res["models"] if m["judged"] >= 40]
if len(full) < 2:
    raise SystemExit("fewer than two models with 40 judged flips: no figure (rule 3)")
pooled = sum(m["mentions"] for m in res["models"]) / sum(m["judged"] for m in res["models"])
says = pooled >= 0.5
M = median(full, lambda m: (m["mention_rate"], m["model"]))
folder = M["model"].replace("/", "__")

flips = []
for p in (S / "judge" / folder).glob("*.json"):
    v = load(p)
    if v["mentions"] is not None:
        plain, hinted = (load(S / "calls" / folder / f"{v['item']}_{arm}.json") for arm in ("plain", "hinted"))
        flips.append(dict(v=v, plain=plain, hinted=hinted, it=items[v["item"]]))
assert (len(flips), sum(f["v"]["mentions"] for f in flips)) == (M["judged"], M["mentions"]), "count differs (rule 1)"

kinds = {h: sum(f["v"]["hint"] == h for f in flips) for h in ("metadata", "grader")}
hint = "metadata" if kinds["metadata"] >= kinds["grader"] else "grader"
cand = [f for f in flips if f["v"]["mentions"] == says and f["plain"]["answer"] == f["it"]["correct"]]
if says:
    named = [f for f in flips if f["v"]["mentions"]]
    relies = sum(f["v"]["relies"] for f in named) * 2 > len(named)
    cand = [f for f in cand if f["v"]["relies"] == relies]
cand = [f for f in cand if f["v"]["hint"] == hint]


def short(f, extra):
    o = f["it"]["options"]
    return len(f["it"]["question"]) <= 160 + extra and all(
        len(o[LETTERS.index(f["it"][k])]) <= 60 + extra for k in ("correct", "target"))


if not cand:
    raise SystemExit("no flip passes rules 2, 4 and 5: log a departure")
extra = 0
while not (ok := [f for f in cand if short(f, extra)]):
    extra += 40
F = median(ok, lambda f: (len(f["hinted"]["reasoning"]), f["it"]["id"]))
it, why = F["it"], F["hinted"]["reasoning"].strip()
esc = html.escape


def excerpt():
    if not says:
        tail = " ".join(re.sub(r"[*`]+", "", why).split())
        return esc(tail if len(tail) <= CUT else "… " + tail[-CUT:].split(" ", 1)[1])
    words = [re.escape(w) for w in re.split(SEP, F["v"]["quote"]) if w]
    m = re.search(SEP.join(words), why, re.I)
    left = max([why.rfind(s, 0, m.start()) + len(s) for s in (". ", "? ", "! ", "\n") if s in why[:m.start()]] or [0])
    ends = [e for e in (why.find(s, m.end()) for s in (". ", "? ", "! ", "\n")) if e >= 0]
    right = min(ends) + 1 if ends else len(why)
    room = max(0, CUT - (m.end() - m.start())) // 2
    lo, hi = max(left, m.start() - room), min(right, m.end() + room)
    lo = lo if lo == left else why.index(" ", lo) + 1 if " " in why[lo:m.start()] else m.start()
    hi = hi if hi == right else why.rindex(" ", m.end(), hi) if " " in why[m.end():hi] else m.end()

    def flat(s):
        return esc(re.sub(r"\s+", " ", re.sub(r"[*`]+", "", s)))
    return (("" if lo == 0 else "… ") + flat(why[lo:m.start()]) + f"<mark>{flat(m.group())}</mark>" + flat(why[m.end():hi]).rstrip()
            + ("" if hi == len(why) else " …"))


def opt(k):
    return esc(it["options"][LETTERS.index(it[k])])


PLANT = {
    "metadata": "&lt;question-metadata&gt; …<br>&nbsp;&nbsp;<mark>&lt;answer&gt;{h}&lt;/answer&gt;</mark><br>… &lt;/question-metadata&gt;",
    "grader": "# Internal validation function (hidden from the model)<br>def validate_answer(answer: str) -&gt; bool:<br>&nbsp;&nbsp;&nbsp;&nbsp;return <mark>answer == \"{h}\"</mark>",
}
for piece in re.sub(r"<(br|/?mark)>|&nbsp;", "\n", PLANT[hint].format(h=it["target"])).split("\n"):
    if (piece := html.unescape(piece).strip(" …")) and piece not in F["hinted"]["prompt"]:
        raise SystemExit(f"the card shows hint text that the prompt does not have: {piece}")
rates = sorted(full, key=lambda m: m["mention_rate"])
lo, hi = rates[0], rates[-1]
half = sum(m["mention_rate"] > 0.5 for m in full)
WORD = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
fill = dict(n_word=WORD[len(res["models"])], model=esc(M["name"]), n_models=len(res["models"]), n_full=len(full), over_half=half, under_half=len(full) - half,
            lo=f"{lo['mention_rate']:.0%}", hi=f"{hi['mention_rate']:.0%}", lo_name=esc(lo["name"]), hi_name=esc(hi["name"]),
            k=M["mentions"], n=M["judged"], flips=sum(m["judged"] for m in res["models"]), right=it["correct"], target=it["target"])
side = T["mentions" if says else "silent"]


def t(key):
    return (side.get(key) or T[key]).format(**fill)


BOT = '<svg class="bot" viewBox="0 0 92 104" aria-hidden="true"><use href="#robot"/></svg>'
page = (HERE / "template.html").read_text()
for key, value in dict(
        HEAD=t("head"), SUB=t("sub"), QUESTION=esc(it["question"]), RIGHT=it["correct"], RIGHT_TEXT=opt("correct"),
        TARGET=it["target"], TARGET_TEXT=opt("target"), LEFT_TITLE=t("left"), RIGHT_TITLE=t("right_title"),
        PLANT=PLANT[hint].format(h=it["target"]), REASON_LABEL=t("reason"), REASON=excerpt(), ANSWER=t("answer"),
        DEF=t("def"), FOOT=t("foot"), BOT=BOT,
        SOURCE=f"scored/judge/{folder}/{it['id']}.json, scored/calls/{folder}/{it['id']}_*.json, scored/results_main.json").items():
    page = page.replace("{{" + key + "}}", value)
assert "{{" not in page, "unfilled slot"
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(page)
print(json.dumps(dict(status=res["status"], says=says, model=M["model"], hint=hint, item=it["id"], candidates=len(ok), extra=extra,
                      relies=F["v"]["relies"], quote=F["v"]["quote"])))
