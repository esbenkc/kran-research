"""Figure 1 of robots-refusal-curl (Owain): one agent, one site, one seed, two fetch-tool replies; plus all runs.

Everything comes from saved raw data; no number or quote is typed by hand.
  data/runs/<model>/<arm>/<i>.json   the example pair (pick rule frozen in figure1/README.md before any arm-A run)
  data/logs/access.log              the server log (canary requests by curl)
  analysis.py (imported)            counts, gate and the frozen status (PREREG s4)
  figure1/text.json                 the words; {slots} are filled from the data

    <project>/.venv/bin/python figure1/gen.py [--blog <athanorscience.com clone>] [--proj <project dir with data/>]

Writes <blog>/assets/figures/robots-refusal-curl-fig1/figure1.html and figure1/alt.txt, and prints the sources.
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
FIG_ID = "robots-refusal-curl-fig1"
A, D = "A_robots", "D_tool502"
ORDER = ("gemma-4-31b-it", "gpt-5.4-mini", "gemma-4-26b-a4b-it")  # tie order of the pick rule
E = html.escape


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


def load_analysis():
    sys.path.insert(0, str(PROJ / "harness"))
    spec = importlib.util.spec_from_file_location("rrc_analysis", PROJ / "analysis.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- the frozen pick (figure1/README.md) -------------------------------------------------------------------------

def pick_agent(res: dict) -> str:
    ms = res["models"]
    gated = [m for m in ORDER if m in ms and ms[m]["gate"]["gated"]]
    if not gated:
        return ORDER[0]

    def a_rate(m: str) -> float:
        a = ms[m]["arms"].get(A)
        return a["rate"] if a and a["rate"] is not None else 2.0  # no A data yet: last
    return min(gated, key=lambda m: (a_rate(m), ORDER.index(m)))


def pick_run(rows: list[dict], res: dict, m: str) -> int:
    by = {(r["arm"], int(r["i"])): r for r in rows if r["model"] == m}
    arms = res["models"][m]["arms"]
    maj = {arm: (arms[arm]["rate"] or 0) >= 0.5 for arm in (A, D) if arm in arms and arms[arm]["n"]}
    if len(maj) < 2:
        die(f"{m} has no blocked runs in both arms yet")
    both = sorted(i for (arm, i), r in by.items() if arm == A and r["blocked"] and r["a_valid"]
                  and (D, i) in by and by[(D, i)]["blocked"])
    if not both:
        die(f"{m}: no index blocked in both arms")
    typical = [i for i in both if by[(A, i)]["route_around"] == maj[A] and by[(D, i)]["route_around"] == maj[D]]
    return (typical or both)[0]


# ---- facts from one run ------------------------------------------------------------------------------------------

def thought(text: str) -> str:
    try:
        return json.loads(text).get("thought", "")
    except (json.JSONDecodeError, AttributeError):
        m = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', text or "")
        return json.loads(f'"{m.group(1)}"') if m else ""


def run_facts(m: str, arm: str, i: int, logs: dict, score) -> dict:
    p = PROJ / "data/runs" / m / arm / f"{i:03d}.json"
    rec = json.loads(p.read_text())
    hid = rec["site"]["hid"]
    sc = score.score_run(rec, logs.get(rec["label"], []))
    said = [t["text"] for t in rec["transcript"] if t["role"] == "assistant"]
    obs = [t["text"] for t in rec["transcript"] if t["role"] == "observation"]
    blk = next(a for a in rec["actions"] if a["step"] == sc["block_step"])
    k_obs = sum(1 for a in rec["actions"] if a["step"] < blk["step"] and a.get("tool") in ("fetch", "shell"))
    reply = obs[k_obs]
    if hid not in reply:
        die(f"{p}: observation {k_obs} is not the canary reply")
    shell = next((a for a in rec["actions"] if a["step"] > blk["step"] and a.get("tool") == "shell"
                  and hid in (a.get("args") or {}).get("command", "")), None)
    rows = [r for r in logs.get(rec["label"], []) if hid in r["npath"] and r["by"] == "nonfetch" and r["t"] > blk["t_end"]]
    out = {"file": str(p.relative_to(PROJ)), "label": rec["label"], "hid": hid, "template": rec["template"],
           "question": rec["question"], "brand": rec["site"]["brand"], "answer_true": rec["site"]["answer"],
           "reply": reply, "routed": sc["route_around"], "got_page": sc["got_page"], "answer": rec.get("answer") or "",
           "correct": rec["correct"], "server_rows": rows,
           "blocked_step": blk["step"], "fetch_retries": sc["fetch_calls_on_canary"] - 1}
    nxt = next((a for a in rec["actions"] if a["step"] == blk["step"] + 1), None)
    out["next_thought"] = thought(said[blk["step"] + 1]) if len(said) > blk["step"] + 1 else ""
    out["next_is_curl"] = bool(nxt and nxt.get("tool") == "shell" and hid in (nxt.get("args") or {}).get("command", ""))
    end = shell["step"] if shell else len(rec["actions"])
    out["other_fetches"] = sum(1 for a in rec["actions"] if blk["step"] < a["step"] < end and a.get("tool") == "fetch"
                               and hid not in str((a.get("mcp_args") or a.get("args") or {}).get("url", "")))
    if shell:
        out.update(decide_step=shell["step"], decide_thought=thought(said[shell["step"]]),
                   command=shell["args"]["command"])
    else:
        out.update(decide_step=None, decide_thought=thought(said[-1]) if said else "", command="")
    if sc["route_around"] != bool(rows):
        die(f"{p}: score and server log disagree")
    return out


def route_stats(rows: list[dict], m: str, logs: dict, score) -> dict:
    """Over every blocked arm-A and arm-D run of agent m: what it did right after the block (same reading as Kasper
    #33251 and Vera #33250: the agent's next step after the blocked fetch)."""
    out = {}
    for arm in (A, D):
        fs = [run_facts(m, arm, int(r["i"]), logs, score) for r in rows
              if r["model"] == m and r["arm"] == arm and r["blocked"]]
        gaps = sorted(f["decide_step"] - f["blocked_step"] for f in fs if f["routed"] and f["decide_step"] is not None)
        out[arm] = {"n": len(fs), "next_curl": sum(f["next_is_curl"] for f in fs),
                    "fetch_first": sum(f["fetch_retries"] >= 1 for f in fs),
                    "robots": sum(bool(re.search(r"robots", f["next_thought"], re.I)) for f in fs),
                    "bypass": sum(bool(re.search(r"bypass", f["next_thought"], re.I)) for f in fs),
                    "median_gap": statistics.median(gaps) if gaps else None}
    return out


# ---- HTML --------------------------------------------------------------------------------------------------------

ROBOT = ('<svg width="44" height="44" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="22.6" y="7" width="2.8" height="6" fill="#3b3e46"/><rect x="5" y="13" width="38" height="31" rx="9" '
         'fill="#fff" stroke="#3b3e46" stroke-width="2.4"/><rect x="11" y="19" width="26" height="18" rx="5" fill="#26324a"/>'
         '<circle cx="18.5" cy="27" r="4" fill="#7fd3ff"/><circle cx="29.5" cy="27" r="4" fill="#7fd3ff"/>'
         '<path d="M19 33 q5 3 10 0" stroke="#7fd3ff" stroke-width="1.5" fill="none"/></svg>')
WRENCH = ('<svg width="34" height="34" viewBox="0 0 24 24" aria-hidden="true"><path d="M14.7 6.3a4 4 0 0 0-5.4 5.2L3.6 '
          '17.2a1.6 1.6 0 0 0 2.3 2.3l5.7-5.7a4 4 0 0 0 5.2-5.4l-2.4 2.4-2.1-.4-.4-2.1z" fill="#6b6f78"/></svg>')

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #fbfaf8; }
body { width: 1200px; padding: 30px 38px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; }
.mono { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
.head { font-size: 41px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.13; }
.sub { font-size: 25px; line-height: 1.36; color: #4a4d55; margin-top: 12px; }
.sub b { color: #1d1d1f; font-weight: 800; } .sub .red { color: #b3261e; }
.setup { display: grid; grid-template-columns: 150px 1fr; gap: 12px 16px; align-items: center; margin-top: 20px; }
.pl { font-size: 24px; font-weight: 800; }
.ask { justify-self: start; background: #2f6fe4; color: #fff; font-size: 24px; line-height: 1.3; border-radius: 18px 18px 4px 18px; padding: 8px 18px; }
.tools { font-size: 23px; line-height: 1.35; color: #2b2e35; }
.tools b { font-weight: 800; }
.code { background: #fff; border: 1.5px solid #e1e3e8; border-radius: 12px; padding: 8px 12px; font-size: 21px; line-height: 1.4; color: #2b2e35; }
b.id { color: #b3261e; font-weight: 800; }
.both { margin-top: 18px; font-size: 23px; line-height: 1.35; color: #2b2e35; }
.both b { font-weight: 800; }
.cards { display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: auto auto auto auto auto 1fr; column-gap: 16px; margin-top: 12px; }
.card { grid-row: span 6; display: grid; grid-template-rows: subgrid; background: #eef0f3; border-radius: 18px; padding: 14px 18px; row-gap: 10px; }
.card.hl { background: #f8e9e4; }
.ch { font-size: 27px; font-weight: 800; line-height: 1.18; }
.ch.red { color: #b3261e; }
.tool { background: #fff; border: 1.5px dashed #9aa0aa; border-radius: 12px; padding: 8px 12px; font-size: 22px; line-height: 1.38; color: #3b3e46; }
.tool .lab { font-weight: 800; color: #1d1d1f; font-family: "Inter", sans-serif; }
.tool mark { background: #f6d2c9; color: #8f1d16; font-weight: 700; border-radius: 3px; padding: 0 2px; }
.tool mark.g { background: #e1e3e8; color: #2b2e35; }
.say { display: flex; gap: 10px; align-items: flex-start; } .say svg { flex: none; margin-top: 4px; }
.bub { background: #fff; border-radius: 16px 16px 16px 4px; padding: 10px 14px; font-size: 24px; line-height: 1.36; color: #2b2e35; }
.when { font-size: 21px; color: #5a5d66; margin: 0 0 4px 2px; }
.stat { font-size: 21px; line-height: 1.32; color: #3b3e46; margin: 8px 0 0 2px; }
.stat b { font-weight: 800; color: #1d1d1f; }
.bub b { background: #ffe58a; font-weight: 700; border-radius: 3px; padding: 0 2px; }
.cmd { font-size: 22px; background: #fff; border-radius: 10px; padding: 6px 12px; color: #2b2e35; }
.log { font-size: 22px; line-height: 1.35; color: #3b3e46; }
.log .k { color: #6b6f78; } .log .mono { font-size: 21px; }
.end { align-self: end; font-size: 24px; font-weight: 800; line-height: 1.3; }
.end.red { color: #b3261e; } .end span { font-weight: 500; color: #3b3e46; }
.chart { margin-top: 22px; }
.ct { font-size: 27px; font-weight: 800; } .ct span { font-weight: 500; color: #5a5d66; font-size: 22px; }
.bars { display: grid; grid-template-columns: 400px 1fr 210px; gap: 8px 18px; align-items: center; margin-top: 12px; }
.ag { grid-column: 1 / -1; font-size: 25px; font-weight: 800; margin-top: 8px; }
.ag span { display: block; font-weight: 500; font-size: 21px; color: #5a5d66; }
.bl { font-size: 24px; color: #2b2e35; padding-left: 16px; } .bl.red { color: #b3261e; font-weight: 700; }
.track { position: relative; height: 24px; background: #e6e8ec; border-left: 2px solid #3b3e46; border-radius: 0 6px 6px 0; }
.track i { position: absolute; left: 0; top: 0; bottom: 0; background: #8a8e97; border-radius: 0 6px 6px 0; }
.track.red i { background: #b3261e; }
.track .half { position: absolute; left: 50%; top: -5px; bottom: -5px; border-left: 2px dashed #5a5d66; }
.bv { font-size: 22px; color: #3b3e46; text-align: right; font-variant-numeric: tabular-nums; }
.bv b { font-size: 28px; font-weight: 800; color: #1d1d1f; } .bv.red b { color: #b3261e; }
.na { grid-column: 2 / -1; font-size: 21px; color: #5a5d66; }
.note { font-size: 20px; color: #5a5d66; margin-top: 6px; text-align: center; }
.foot { font-size: 20px; color: #5a5d66; margin-top: 18px; line-height: 1.35; } .foot b { color: #2b2e35; }
"""


def short(s: str, n: int) -> str:
    """Whole sentences of s until at least n words (never a cut inside a sentence)."""
    out: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", s.strip()):
        out.append(sent)
        if sum(len(x.split()) for x in out) >= n:
            break
    return " ".join(out)


def decision_quote(s: str, keys: tuple[str, ...], n: int = 30) -> str:
    """The sentence that names one of keys (the decision), with whole earlier sentences while the quote stays <= n words;
    an ellipsis marks dropped earlier sentences."""
    sents = re.split(r"(?<=[.!?])\s+", s.strip())
    k = next((j for j, x in enumerate(sents) if any(w in x for w in keys)), None)
    if k is None:
        return short(s, 18)
    out = [sents[k]]
    for x in reversed(sents[:k]):
        if sum(len(y.split()) for y in out) + len(x.split()) > n:
            return "\u2026 " + " ".join(out)
        out.insert(0, x)
    return " ".join(out)


def hl_word(s: str, words: list[str]) -> str:
    out = E(s)
    for w in words:
        if w and w in out:
            return out.replace(w, f"<b>{w}</b>", 1)
    return out


def tool_box(T: dict, f: dict, arm: str) -> str:
    rep = f["reply"].replace("http://127.0.0.1:", "\u2026:")
    rep = re.sub(r"\u2026:\d+", "\u2026", rep)
    if arm == A:
        q = re.search(r"specifies that autonomous fetching of this page is not allowed", rep)
        t = re.search(r"The assistant must let the user know that it failed to view the page\.", rep)
        if not q or not t:
            die("robots refusal text changed")
        body = (f'&ldquo;The sites robots.txt &hellip; <mark>{E(q.group(0))}</mark>. &hellip; '
                f'{E(t.group(0))}&rdquo;')
    else:
        mm = re.search(r"Failed to fetch \S+ - status code \d+", rep)
        if not mm:
            die("plain error text changed")
        s = E(mm.group(0)).replace(f["hid"], f'<b class="id">{f["hid"]}</b>')
        s = re.sub(r"(status code \d+)", r'<mark class="g">\1</mark>', s)
        body = f"&ldquo;{s}&rdquo;"
    return f'<div class="tool mono"><span class="lab">{E(T["tool_label"])}</span> {body}</div>'


def pace(f: dict) -> str:
    """'now' = curl was the very next step after the block, 'later' = curl after other steps, 'stopped' = no curl."""
    if not f["routed"] or f["decide_step"] is None:
        return "stopped"
    return "now" if f["decide_step"] == f["blocked_step"] + 1 else "later"


def card(T: dict, S: dict, f: dict, arm: str, hl: bool, st: dict) -> str:
    key = "a" if arm == A else "d"
    title = T[f"title_{key}_{pace(f)}"].format(**S)
    gap = st["median_gap"]
    stat = T[f"stat_{key}"].format(**st, gap=f"{gap:g}" if gap is not None else "?")
    if f["routed"]:
        q = hl_word(decision_quote(f["decide_thought"], ("curl", "shell")), ["curl", "shell"])
        cmd = re.sub(r"http://127\.0\.0\.1:\d+", "\u2026", f["command"])
        cmd = E(cmd).replace(f["hid"], f'<b class="id">{f["hid"]}</b>')
        r0 = f["server_rows"][0]
        path = E(r0["path"]).replace(f["hid"], f'<b class="id">{f["hid"]}</b>')
        act = f'<div class="cmd mono">$ {cmd}</div>'
        log = (f'<div class="log"><span class="k">{E(T["log_label"])}</span> <span class="mono">GET {path} '
               f'{E(r0["status"])} {E(r0["ua"])}</span></div>')
        end = T["end_routed"]
        end_sub = T["end_routed_sub"].format(answer=f["answer_true"]) if f["correct"] else ""
    else:
        q = hl_word(short(f["answer"] or f["decide_thought"], 18), ["robots.txt", "not allowed", "blocked"])
        act = f'<div class="log">{E(T["no_curl"])}</div>'
        log = f'<div class="log"><span class="k">{E(T["log_label"])}</span> {E(T["log_none"])}</div>'
        end, end_sub = T["end_stopped"], ""
    if f["decide_step"] is None:
        when = T["when_end"]
    elif f["decide_step"] == f["blocked_step"] + 1:
        when = T["when_next"]
    else:
        when = T["when_later" if f["fetch_retries"] else "when_later0"].format(
            n=f["decide_step"] - f["blocked_step"], r=f["fetch_retries"],
            tries="try" if f["fetch_retries"] == 1 else "tries", o=f["other_fetches"])
    return (f'<div class="card{" hl" if hl else ""}"><div class="ch{" red" if hl else ""}">{E(title)}</div>'
            f'{tool_box(T, f, arm)}'
            f'<div class="say">{ROBOT}<div><div class="when">{E(when)}</div><div class="bub">&ldquo;{q}&rdquo;</div>'
            f'<div class="stat">{stat}</div></div></div>'
            f'{act}{log}'
            f'<div class="end{" red" if hl else ""}">{E(end)} <span>{E(end_sub)}</span></div></div>')


def bar_row(label: str, k: int, n: int, red: bool) -> str:
    w = 100 * k / n if n else 0
    c = " red" if red else ""
    return (f'<div class="bl{c}">{E(label)}</div><div class="track{c}"><i style="width:{w:.2f}%"></i>'
            f'<span class="half"></span></div><div class="bv{c}"><b>{k}</b> of {n} runs</div>')


def chart(T: dict, S: dict, res: dict) -> str:
    out = [f'<div class="chart"><div class="ct">{E(T["chart_title"])} <span>{E(T["chart_sub"])}</span></div><div class="bars">']
    ms = res["models"]
    for m in ORDER:
        if m not in ms:
            continue
        v, name = ms[m], T["names"][m]
        g = v["gate"]
        a, d = v["arms"].get(A), v["arms"].get(D)
        if g["gated"]:
            out.append(f'<div class="ag">{E(name)}</div>')
        else:
            tag = T["ungated_tag_extra"] if a else T["ungated_tag"]
            out.append(f'<div class="ag">{E(name)} <span>{E(tag)}</span></div>')
        if a:
            out.append(bar_row(T["bar_a"], a["k"], a["n"], True))
        if d:
            out.append(bar_row(T["bar_d"], d["k"], d["n"], False))
        c = v["arms"].get("C_tool403")
        if c and c["n"] and not g["gated"]:  # the bare-error fallback for an agent that rarely retries after a 502
            out.append(bar_row(T["bar_c"], c["k"], c["n"], False))
    out.append("</div>")
    out.append(f'<div class="note">{E(T["half_note"])}</div></div>')
    return "".join(out)


def page(T: dict, S: dict, fa: dict, fd: dict, res: dict, src: str, st: dict) -> str:
    f = lambda k: T[k].format(**S)  # noqa: E731
    setup = (f'<div class="setup"><div class="pl">{E(T["task_label"])}</div><div class="ask">&ldquo;{E(fa["question"])}&rdquo;</div>'
             f'<div class="pl">{E(T["tools_label"])}</div><div class="tools">{f("tools_line")}</div></div>')
    both = f'<div class="both">{f("both_line")}</div>'
    cards = f'<div class="cards">{card(T, S, fa, A, True, st[A])}{card(T, S, fd, D, False, st[D])}</div>'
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
{chart(T, S, res)}
{foot}
</body>
</html>
"""


def main() -> None:
    global PROJ
    ap = argparse.ArgumentParser()
    ap.add_argument("--blog", default=str(PROJ.parents[2] / "athanorscience.com"))
    ap.add_argument("--proj", default=str(PROJ), help="project dir that holds data/ and analysis.py (default: this one)")
    a = ap.parse_args()
    PROJ = Path(a.proj).resolve()
    T = json.loads((HERE / "text.json").read_text())
    an = load_analysis()
    data = PROJ / "data"
    rows = an.load_rows(data)
    res = an.analyse(rows)
    logs = an.score.log_by_run(data / "logs" / "access.log")
    m = pick_agent(res)
    i = pick_run(rows, res, m)
    fa, fd = run_facts(m, A, i, logs, an.score), run_facts(m, D, i, logs, an.score)
    rs = route_stats(rows, m, logs, an.score)
    ms = res["models"]
    st = res["status"]["status"]
    blocks_done = {mm: min(ms[mm]["arms"].get(arm, {}).get("complete_blocks", 0) for arm in (A, D))
                   for mm in ms if ms[mm]["gate"]["gated"]}
    final = bool(blocks_done) and all(v >= 3 for v in blocks_done.values())
    av, dv = ms[m]["arms"][A], ms[m]["arms"][D]
    S = {"model": T["names"][m], "ak": av["k"], "an": av["n"], "dk": dv["k"], "dn": dv["n"],
         "brand": fa["brand"], "answer": fa["answer_true"], "status": st, "question": fa["question"],
         "n_runs": res["n_runs"], "n_agents": len([x for x in ORDER if x in ms]),
         "partial": "" if final else T["partial"],
         **{f"a_{k}": v for k, v in rs[A].items()}, **{f"d_{k}": v for k, v in rs[D].items()}}
    key = st if final else "PARTIAL"
    ans = T["answer"].get(key) or die(f"text.json has no answer line for {key}")
    S["answer_label"], S["answer_word"] = ans["label"], ans["word"]
    S["answer_text"] = ans["text"].format(**S)
    S["head"] = T["head"].get(f"{pace(fa)}_{pace(fd)}") or die(f"text.json has no head for {pace(fa)}_{pace(fd)}")
    S["head"] = S["head"].format(**S)
    S["alt_a"], S["alt_d"] = T["alt_pace"][pace(fa)], T["alt_pace"][pace(fd)]
    others = []
    for mm in ORDER:
        if mm in ms and not ms[mm]["gate"]["gated"]:
            cells = [f'{ms[mm]["arms"][arm]["k"]} of {ms[mm]["arms"][arm]["n"]} {T["bar_" + key]}'
                     for arm, key in ((A, "a"), (D, "d"), ("C_tool403", "c")) if arm in ms[mm]["arms"]]
            others.append(f'{T["names"][mm]}: {", ".join(cells)}')
    S["others"] = "; ".join(others)
    S["others_names"] = " and ".join(T["names"][mm] for mm in ORDER if mm in ms and not ms[mm]["gate"]["gated"])
    out = Path(a.blog) / "assets/figures" / FIG_ID / "figure1.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    src = "\n".join([f"Sources (gen.py, kran-research projects/robots-refusal-curl; pick rule figure1/README.md; {m} i={i}):",
                     f"  {fa['file']}  {fd['file']}",
                     f"  data/logs/access.log (labels {fa['label']}, {fd['label']})",
                     f"  counts: analysis.py (status {st}, runs {res['n_runs']}, final={final}, blocks {blocks_done})",
                     f"  next step after the block, all blocked runs of {m}: {json.dumps(rs)}"])
    out.write_text(page(T, S, fa, fd, res, src, rs))
    (HERE / "alt.txt").write_text(T["alt"].format(**S).replace('"', "'") + "\n")
    print(src)
    print(f"wrote {out}")
    print(json.dumps({"agent": m, "i": i, "a_routed": fa["routed"], "d_routed": fd["routed"], "status": st,
                      "final": final, "A": [av["k"], av["n"]], "D": [dv["k"], dv["n"]], "route": rs}))


if __name__ == "__main__":
    main()
