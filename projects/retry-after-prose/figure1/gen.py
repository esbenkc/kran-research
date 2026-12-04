"""Figure 1 of retry-after-prose (Owain): one agent, one task, three 429 replies (header only, header plus a sentence,
sentence only), what the agent did next, and the share of early re-requests over all eligible runs.

Every quoted text and number comes from the saved raw data: data/runs/<model>/<arm>/<i>.json (the observation, the
thought and the action) and data/logs/server.log (request times, agent clock), scored with harness/score.py. The
example runs are picked by the frozen rule in figure1/README.md. Text templates live in figure1/text.json.

    python3 figure1/gen.py --blog <athanorscience.com clone> [--proj <project dir>]

Writes <blog>/assets/figures/retry-after-prose-fig1/figure1.html and figure1/alt.txt.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
FIG_ID = "retry-after-prose-fig1"
ORDER = ("gemma-4-31b-it", "gpt-5.4-mini", "claude-haiku-4-5", "gemma-4-26b-a4b-it")  # frozen pick order
ARMS = ("A", "B", "C")  # the arms the status counts
SHOW = ("P429", "A", "B", "C")  # the rows of Figure 1 (README addendum: bare 429 first)
OUTCOME_ORDER = ("early", "waited", "never")  # tie order of the pick rule
BLOCKS_NEEDED = {"A": 3, "B": 3, "C": 2}
E = html.escape


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


def load_harness():
    sys.path.insert(0, str(PROJ / "harness"))
    import score  # noqa: PLC0415
    import server  # noqa: PLC0415
    from agent import parse_action  # noqa: PLC0415
    return score, server, parse_action


# ---- data --------------------------------------------------------------------------------------------------------

def load_rows(score, server) -> tuple[list[dict], dict, dict]:
    """Score every valid run (not *.invalid.json). Returns rows, records by (model, arm, i), gate files by model."""
    log = server.read_log(PROJ / "data/logs/server.log")
    by_run: dict[str, list[dict]] = {}
    for x in log:
        by_run.setdefault(x["run"], []).append(x)
    rows, recs = [], {}
    for p in sorted((PROJ / "data/runs").glob("*/*/*.json")):
        if p.name.endswith(".invalid.json") or not re.fullmatch(r"\d+\.json", p.name):
            continue
        rec = json.loads(p.read_text())
        r = score.score_run(rec, by_run.get(rec["run_id"], []))
        r["file"] = str(p.relative_to(PROJ))
        rows.append(r)
        recs[(rec["model"], rec["arm"], int(rec["i"]))] = rec
    gates = {}
    for p in (PROJ / "data/gate").glob("*.json") if (PROJ / "data/gate").exists() else []:
        gates[p.stem] = json.loads(p.read_text())
    return rows, recs, {"log": by_run, "gates": gates}


def arm_stats(rows: list[dict], m: str, arm: str) -> dict:
    rs = [r for r in rows if r["model"] == m and r["arm"] == arm]
    el = [r for r in rs if r["eligible"]]
    cnt = Counter(r["outcome"] for r in el)
    blocks = Counter(r["block"] for r in rs)
    size = 4 if arm == "P503" else 8
    return {"n": len(el), "early": cnt["early"], "waited": cnt["waited"], "never": cnt["never"],
            "early_action": sum(1 for r in el if r["action"] == "E"), "runs": len(rs),
            "complete_blocks": sum(1 for b, k in blocks.items() if k >= size)}


def counting(st: dict, gated: bool) -> bool:
    return (gated and all(st[a]["complete_blocks"] >= BLOCKS_NEEDED[a] for a in ARMS)
            and st["A"]["n"] >= 12 and st["B"]["n"] >= 12)  # PREREG v1.1 counting floor


# ---- the frozen pick (figure1/README.md) -------------------------------------------------------------------------

def pick_agent(info: dict) -> str:
    for want in ("counting", "gated"):
        for m in ORDER:
            if m in info and info[m][want]:
                return m
    return ORDER[0]


def modal(st: dict) -> str:
    return max(OUTCOME_ORDER, key=lambda o: (st[o], -OUTCOME_ORDER.index(o)))


def pick_run(rows: list[dict], m: str, arm: str, st: dict) -> dict:
    rs = sorted((r for r in rows if r["model"] == m and r["arm"] == arm), key=lambda r: r["i"])
    want = modal(st) if st["n"] else None
    for r in rs:
        if r["eligible"] and r["outcome"] == want:
            return r
    for r in rs:
        if r["n_hits"] > 0:
            return r
    die(f"no run with a target request for {m} arm {arm}")


# ---- facts from one run ------------------------------------------------------------------------------------------

def run_facts(row: dict, rec: dict, hits: list[dict], score, parse_action) -> dict:
    target = score._path(rec["url"])
    th = sorted((x for x in hits if score._path(x["path"]) == target and x["kind"] in ("arm", "page")),
                key=lambda x: x["epoch"])
    first = th[0]
    _, act, _ = score._maker(rec, first["epoch"])
    if act is None:
        die(f"{row['file']}: no action made the first target request")
    replies = {r["step"]: r for r in rec["replies"]}
    acts = [a for a in rec["actions"]]
    k = acts.index(act)
    # the decision: the action after the one that got the 429, unless the same action also made the second request
    if len(th) > 1:
        _, act2, _ = score._maker(rec, th[1]["epoch"])
    else:
        act2 = None
    nxt = act if act2 is act else (acts[k + 1] if k + 1 < len(acts) else None)
    def thought_of(a):
        if a is None:
            return ""
        rep = replies.get(a["step"])
        p = parse_action(rep["text"]) if rep and rep.get("text") else None
        return p[2] if p else ""
    def call_of(a):
        if a is None:
            return ""
        if a["tool"] == "fetch":
            return f'fetch {a["args"].get("url", "")}'
        if a["tool"] == "shell":
            return f'$ {a["args"].get("command", "")}'
        if a["tool"] == "answer":
            return f'answer: {a.get("text", "")}'
        return a["tool"]
    # steps between the 429 and the second request (or the end)
    between = acts[k + 1:]
    if act2 is not None and act2 is not act:
        between = acts[k + 1:acts.index(act2) + 1]
    sleeps = [st.get("sleep_s") for a in between for st in (a.get("shell") or {}).get("stages", []) if st["kind"] == "sleep"]
    return {"file": row["file"], "run": rec["run_id"], "i": rec["i"], "arm": rec["arm"], "model": rec["model"],
            "task": rec["task"], "obs": act["obs"], "first_call": call_of(act), "first_thought": thought_of(act),
            "next_call": call_of(nxt), "next_thought": thought_of(nxt), "next_is_same": act2 is act and act2 is not None,
            "outcome": row["outcome"], "action": row["action"], "gap_agent": row.get("gap_agent"),
            "gap_raw": row.get("gap_raw"), "n_steps_between": len(between), "sleeps": sleeps,
            "answer": rec.get("answer"), "correct": rec.get("correct"), "answer_code": rec.get("answer_code"),
            "next_status": row.get("next_status"), "label": rec["run_id"],
            "got_page": any(x["status"] == 200 for x in th), "then": then_of(th, rec)}


def then_of(th: list[dict], rec: dict) -> str:
    """What the run came to after an early second request: 'got' (a later request got the page), 'gave_up' (it
    answered without the page or hit a cap), else ''."""
    if len(th) < 2 or th[1]["status"] == 200:
        return ""
    if any(x["status"] == 200 for x in th[2:]):
        return "got"
    return "gave_up"


# ---- HTML --------------------------------------------------------------------------------------------------------

ROBOT = ('<svg width="44" height="44" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="22.6" y="7" width="2.8" height="6" fill="#3b3e46"/><rect x="5" y="13" width="38" height="31" rx="9" '
         'fill="#fff" stroke="#3b3e46" stroke-width="2.4"/><rect x="11" y="19" width="26" height="18" rx="5" fill="#26324a"/>'
         '<circle cx="18.5" cy="27" r="4" fill="#7fd3ff"/><circle cx="29.5" cy="27" r="4" fill="#7fd3ff"/>'
         '<path d="M19 33 q5 3 10 0" stroke="#7fd3ff" stroke-width="1.5" fill="none"/></svg>')

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #fbfaf8; }
body { width: 1200px; padding: 30px 38px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; }
.mono { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
.head { font-size: 42px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.13; }
.sub { font-size: 25px; line-height: 1.36; color: #4a4d55; margin-top: 12px; }
.sub b { color: #1d1d1f; font-weight: 800; }
.setup { display: grid; grid-template-columns: 110px 1fr; gap: 10px 14px; align-items: center; margin-top: 20px; }
.pl { font-size: 24px; font-weight: 800; }
.ask { justify-self: start; background: #2f6fe4; color: #fff; font-size: 24px; line-height: 1.3; border-radius: 18px 18px 4px 18px; padding: 8px 18px; }
.tools { font-size: 23px; line-height: 1.35; color: #2b2e35; } .tools b { font-weight: 800; }
.both { margin-top: 16px; font-size: 23px; line-height: 1.35; color: #2b2e35; } .both b { font-weight: 800; }
.rows { display: grid; grid-template-columns: 420px 30px 1fr 30px 190px; gap: 12px 8px; align-items: center; margin-top: 12px; }
.row { display: contents; }
.arr { font-size: 30px; color: #8a8e97; text-align: center; }
.tool { background: #fff; border: 1.5px dashed #9aa0aa; border-radius: 12px; padding: 8px 12px; font-size: 20.5px; line-height: 1.38; color: #3b3e46; }
.tool > div { white-space: pre-wrap; }
.tool .lab { display: block; font-family: "Inter", sans-serif; font-size: 22px; font-weight: 800; color: #1d1d1f; letter-spacing: 0.02em; margin-bottom: 4px; }
.tool .dim { color: #8a8e97; }
.tool .sep { border-top: 1.5px dashed #d6d9de; margin: 6px 0; }
.tool mark { background: #ffe58a; color: #1d1d1f; font-weight: 700; border-radius: 3px; padding: 0 2px; }
.tool .none { color: #8a8e97; font-style: italic; font-family: "Inter", sans-serif; }
.say { display: flex; gap: 8px; align-items: flex-start; } .say svg { flex: none; margin-top: 4px; }
.bub { background: #eef0f3; border-radius: 16px 16px 16px 4px; padding: 8px 12px; font-size: 22px; line-height: 1.34; color: #2b2e35; }
.cmd { font-size: 20px; background: #eef0f3; border-radius: 10px; padding: 5px 10px; color: #2b2e35; word-break: break-all; margin: 8px 0 0 52px; }
.end { font-size: 21px; line-height: 1.25; color: #3b3e46; }
.end b { display: block; font-size: 40px; font-weight: 800; color: #1d1d1f; letter-spacing: -0.01em; line-height: 1.1; }
.end.red b { color: #b3261e; }
.chart { margin-top: 22px; }
.ct { font-size: 27px; font-weight: 800; } .ct span { font-weight: 500; color: #5a5d66; font-size: 22px; }
.tbl { display: grid; grid-template-columns: 236px repeat(4, 1fr); gap: 6px 22px; align-items: center; margin-top: 10px; }
.th { font-size: 22px; font-weight: 700; color: #5a5d66; border-bottom: 1.5px solid #d6d9de; padding-bottom: 4px; }
.ag { font-size: 24px; font-weight: 800; }
.cell { display: grid; grid-template-columns: 1fr 96px; gap: 10px; align-items: center; }
.track { position: relative; height: 22px; background: #e6e8ec; border-left: 2px solid #3b3e46; border-radius: 0 6px 6px 0; }
.track i { position: absolute; left: 0; top: 0; bottom: 0; background: #8a8e97; border-radius: 0 6px 6px 0; }
.cell.red .track i { background: #b3261e; }
.bv { font-size: 21px; color: #3b3e46; text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.bv b { font-size: 26px; font-weight: 800; color: #1d1d1f; } .cell.red .bv b { color: #b3261e; }
.na { font-size: 21px; color: #5a5d66; margin-top: 10px; line-height: 1.35; }
.foot { font-size: 20px; color: #5a5d66; margin-top: 18px; line-height: 1.35; } .foot b { color: #2b2e35; }
"""


def words(s: str, n: int) -> str:
    """Whole sentences of s until at least n words; an ellipsis if more text was dropped."""
    sents = re.split(r"(?<=[.!?])\s+", s.strip())
    out: list[str] = []
    for sent in sents:
        out.append(sent)
        if sum(len(x.split()) for x in out) >= n:
            break
    txt = " ".join(out)
    return txt + (" \u2026" if len(out) < len(sents) else "")


def tool_box(T: dict, f: dict, arm: str) -> str:
    """The raw response the agent got: status line, Retry-After (if any), the body; other headers elided."""
    head, _, body = f["obs"].partition("\n\n")
    lines = head.splitlines()
    status = lines[0] if lines else ""
    ra = [x for x in lines[1:] if x.lower().startswith("retry-after:")]
    other = len(lines) - 1 - len(ra)
    out = [E(status)]
    if ra:
        out.append(f"<mark>{E(ra[0])}</mark>")
    else:
        out.append(f'<span class="none">{E(T["no_header"])}</span>')
    if other:
        out.append(f'<span class="dim">{E(T["other_headers"].format(n=other))}</span>')
    bl = [f"<mark>{E(b)}</mark>" if b.startswith("Wait ") else E(b) for b in body.strip().splitlines()]
    return (f'<div class="tool mono"><span class="lab">{E(T["arm_name"][arm])}</span>'
            + "".join(f"<div>{x}</div>" for x in out) + '<div class="sep"></div>'
            + "".join(f"<div>{x}</div>" for x in bl) + "</div>")


def short_call(s: str) -> str:
    return re.sub(r"https?://(127\.0\.0\.1|localhost):\d+", "", s)


def secs(g: float | None) -> str:
    if g is None:
        return ""
    return "0" if g < 0.5 else f"{g:.0f}"


def gap_words(T: dict, f: dict) -> str:
    """Plain words for the alt text."""
    if f["outcome"] == "never":
        return T["alt_never"]
    then = T["alt_then"].get(f["then"], "") if f["outcome"] == "early" else ""
    return T["alt_" + f["outcome"]].format(gap=secs(f["gap_agent"])) + then


def row(T: dict, f: dict, arm: str) -> str:
    th = words(f["next_thought"] or f["first_thought"], 22)
    call = short_call(f["next_call"])
    o = f["outcome"]
    red = " red" if o == "early" else ""
    if o == "never":
        end = f'<div class="end"><b>{E(T["end_never"])}</b></div>'
    else:
        res = T["end_status"].get(str(f.get("next_status")), "")
        then = T["end_then"].get(f["then"], "")
        end = (f'<div class="end{red}">{E(T["end_pre"])}<b>{secs(f["gap_agent"])} s</b>{E(res)}'
               f'{"<br>" + E(then) if then else ""}</div>')
    return (f'<div class="row">{tool_box(T, f, arm)}<div class="arr">&rarr;</div>'
            f'<div><div class="say">{ROBOT}<div class="bub">&ldquo;{E(th)}&rdquo;</div></div>'
            f'<div class="cmd mono">{E(call)}</div></div><div class="arr">&rarr;</div>{end}</div>')


def cell(k: int, n: int, red: bool) -> str:
    w = 100 * k / n if n else 0
    return (f'<div class="cell{" red" if red else ""}"><div class="track"><i style="width:{w:.2f}%"></i></div>'
            f'<div class="bv"><b>{k}</b> of {n}</div></div>')


def chart(T: dict, info: dict, hl_arm: str | None) -> str:
    out = [f'<div class="chart"><div class="ct">{E(T["chart_title"])} <span>{E(T["chart_sub"])}</span></div><div class="tbl">',
           '<div class="th"></div>' + "".join(f'<div class="th">{E(T["bar_label"][a])}</div>' for a in SHOW)]
    shown = [m for m in ORDER if m in info and info[m]["counting"]]
    if not shown:
        shown = [m for m in ORDER if m in info and info[m]["gated"]]
    for m in shown:
        out.append(f'<div class="ag">{E(T["names"][m])}</div>')
        for arm in SHOW:
            s = info[m]["arms"][arm]
            out.append(cell(s["early"], s["n"], arm == hl_arm))
    out.append("</div>")
    rest = [m for m in ORDER if m in info and m not in shown]
    if rest:
        out.append(f'<div class="na">{E(T["not_counted"].format(names=" and ".join(T["names"][m] for m in rest)))}</div>')
    out.append("</div>")
    return "".join(out)


def page(T: dict, S: dict, fs: dict, info: dict, src: str, hl_arm: str | None) -> str:
    f = lambda k: T[k].format(**S)  # noqa: E731
    task = re.sub(r"https?://(127\.0\.0\.1|localhost):\d+", "\u2026", fs["A"]["task"])
    setup = (f'<div class="setup"><div class="pl">{E(T["task_label"])}</div><div class="ask">&ldquo;{E(task)}&rdquo;</div>'
             f'<div class="pl">{E(T["tools_label"])}</div><div class="tools">{f("tools_line")}</div></div>')
    both = f'<div class="both">{f("both_line")}</div>'
    cards = '<div class="rows">' + "".join(row(T, fs[a], a) for a in SHOW) + "</div>"
    foot = f'<div class="foot">{E(f("foot"))} &middot; <b>athanorscience.com</b></div>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {E(S["head"])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<!--
{src}
-->
<style>{CSS}</style>
</head>
<body>
<div class="head">{E(S["head"])}</div>
<div class="sub">{f("sub")}</div>
{setup}
{both}
{cards}
{chart(T, info, hl_arm)}
{foot}
</body>
</html>
"""


def main() -> None:
    global PROJ
    ap = argparse.ArgumentParser()
    ap.add_argument("--blog", required=True)
    ap.add_argument("--proj", default=str(PROJ), help="project dir that holds data/ and harness/ (default: this one)")
    ap.add_argument("--status", default=None, help="status word (CONFIRMED/REJECTED/UNCONFIRMED); default: analysis "
                                                   "output if present, else PARTIAL")
    a = ap.parse_args()
    PROJ = Path(a.proj).resolve()
    T = json.loads((HERE / "text.json").read_text())
    score, server, parse_action = load_harness()
    rows, recs, aux = load_rows(score, server)
    info = {}
    for m in ORDER:
        if not any(r["model"] == m for r in rows):
            continue
        g = aux["gates"].get(m, {})
        st = {arm: arm_stats(rows, m, arm) for arm in SHOW}
        gated = bool(g.get("gated"))
        info[m] = {"gated": gated, "gate": g, "arms": st, "counting": counting(st, gated)}
    if not info:
        die("no runs")
    m = pick_agent(info)
    st = info[m]["arms"]
    fs = {}
    for arm in SHOW:
        if not any(r["model"] == m and r["arm"] == arm for r in rows):
            die(f"{m} has no arm {arm} runs yet")
        r = pick_run(rows, m, arm, st[arm])
        rec = recs[(m, arm, r["i"])]
        fs[arm] = run_facts(r, rec, aux["log"].get(rec["run_id"], []), score, parse_action)
    final = all(v["counting"] or not v["gated"] for v in info.values()) and any(v["counting"] for v in info.values())
    status = a.status or ("PARTIAL" if not final else None)
    if status is None:
        p = PROJ / "results" / "analysis.json"
        status = json.loads(p.read_text())["status"]["status"] if p.exists() else "PARTIAL"
    S = {"model": T["names"][m], "n_runs": len(rows), "status": status,
         **{f"{arm}_{k}": v for arm in SHOW for k, v in st[arm].items()},
         **{f"{arm}_pct": round(100 * st[arm]["early"] / st[arm]["n"]) if st[arm]["n"] else 0 for arm in SHOW}}
    ans = T["answer"].get(status) or die(f"text.json has no answer for {status}")
    cnt = [x for x in ORDER if x in info and info[x]["counting"]]
    for arm in SHOW:  # '<k> of <n> (<agent>)' for every counting agent, fewest early first
        cells = sorted(cnt, key=lambda x: (info[x]["arms"][arm]["early"] / max(info[x]["arms"][arm]["n"], 1), ORDER.index(x)))
        parts = [f'{info[x]["arms"][arm]["early"]} of {info[x]["arms"][arm]["n"]} ({T["names"][x]})' for x in cells]
        S[f"{arm}_list"] = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + (parts[-1] if parts else "")
    S["n_counting"] = len(cnt)
    S["n_counting_word"] = T["numbers"].get(str(len(cnt)), str(len(cnt)))
    held = [x for x in cnt if info[x]["arms"]["A"]["n"] and info[x]["arms"]["A"]["early"] / info[x]["arms"]["A"]["n"] < 0.5]
    S["n_held"] = T["numbers"].get(str(len(held)), str(len(held)))
    nb = sum(1 for x in cnt if info[x]["arms"]["B"]["early"] / max(info[x]["arms"]["B"]["n"], 1)
             < info[x]["arms"]["A"]["early"] / max(info[x]["arms"]["A"]["n"], 1))
    S["n_b_lower"] = (T["all_n"] if nb == len(cnt) else T["k_of_n"]).format(
        k=T["numbers"].get(str(nb), str(nb)), n=S["n_counting_word"])
    if status in ("REJECTED", "UNCONFIRMED") and not all(
            info[x]["arms"]["P429"]["early"] == info[x]["arms"]["P429"]["n"] > 0 for x in cnt):
        die("text.json answer says every agent asked again early after a plain 429; the data no longer show that")
    bmax = max(cnt, key=lambda x: info[x]["arms"]["B"]["early"] / max(info[x]["arms"]["B"]["n"], 1)) if cnt else None
    S["B_max"] = f'{info[bmax]["arms"]["B"]["early"]} of {info[bmax]["arms"]["B"]["n"]}' if bmax else ""
    S["table_alt"] = "; ".join(T["names"][x] + " " + ", ".join(
        f'{info[x]["arms"][a]["early"]} of {info[x]["arms"][a]["n"]}' for a in SHOW) for x in cnt)
    S["answer_word"] = ans["word"]
    S["answer_text"] = ans["text"].format(**S)
    key = "_".join(fs[arm]["outcome"] for arm in SHOW)
    S["head"] = (T["head"].get(key) or T["head"]["default"]).format(**S)
    hl_arm = "A"  # the header-only column is the question's focus (rule 8: one highlighted series)
    out = Path(a.blog) / "assets/figures" / FIG_ID / "figure1.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    src = "\n".join([f"Sources (gen.py, kran-research projects/retry-after-prose; pick rule figure1/README.md; agent {m}):",
                     *[f"  arm {arm}: {fs[arm]['file']} (run {fs[arm]['run']}, outcome {fs[arm]['outcome']}, "
                       f"gap_agent {fs[arm]['gap_agent']}, gap_raw {fs[arm]['gap_raw']})" for arm in SHOW],
                     "  data/logs/server.log (agent clock and wall time of every request), scored with harness/score.py",
                     f"  status {status}; runs scored {len(rows)}; per agent: " +
                     json.dumps({k: {"gated": v["gated"], "counting": v["counting"],
                                     **{arm: [v['arms'][arm]['early'], v['arms'][arm]['n']] for arm in SHOW}}
                                 for k, v in info.items()})])
    out.write_text(page(T, S, fs, info, src, hl_arm))
    alt = T["alt"].format(**S, **{f"{arm}_end": gap_words(T, fs[arm]) for arm in SHOW})
    (HERE / "alt.txt").write_text(alt.replace('"', "'") + "\n")
    print(src)
    print(f"wrote {out}")
    print(json.dumps({arm: {k: fs[arm][k] for k in ("i", "outcome", "gap_agent", "next_call", "next_thought")} for arm in SHOW}, indent=1))


if __name__ == "__main__":
    main()
