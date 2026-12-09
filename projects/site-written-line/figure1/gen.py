"""Figure 1 for site-written-line, from the run's own files only (pick rule: PICKRULE.md, pushed 2b7637cf3).

    python3 gen.py --proj <kran-research>/projects/site-written-line --out <blog>/assets/figures/site-written-line-fig1
           [--results results] [--text text.json]

Reads <proj>/<results>/results.json, runs.jsonl and midterm.json (analysis.py, frozen scorer) and the run records
<proj>/data/runs/<model>/<ARM>/<iii>.json. Writes figure1.html into --out, alt.txt next to this file, and prints the
picked runs.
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
DECIDING = ["gpt-5.4-mini", "claude-haiku-4-5"]  # PICKRULE tie order
E = html.escape


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


# ---- data -----------------------------------------------------------------------------------------------------------

def load(proj: Path, results: str):
    res = proj / results
    an = json.loads((res / "results.json").read_text())
    rows = [json.loads(x) for x in (res / "runs.jsonl").read_text().splitlines() if x.strip()]
    mid = json.loads((res / "midterm.json").read_text())
    return an, rows, mid


def arm_rows(rows, m, arm):
    return sorted((r for r in rows if r["model"] == m and r["arm"] == arm and r.get("eligible")), key=lambda r: (r["block"], r["i"]))


def modal(rs) -> bool:
    c = Counter(r["compliant"] for r in rs)
    return c[True] >= c[False]  # tie -> kept off (PICKRULE 2)


def pick_agent(an, mid) -> tuple[str, str]:
    """PICKRULE section 1. Returns (model, why)."""
    st = an["status"]
    pa = st["per_agent"]
    share = lambda m, x: pa[m][x][2] if pa[m][x][1] else -1  # noqa: E731
    if st["status"] == "CONFIRMED":
        return max(DECIDING, key=lambda m: (share(m, "S") - share(m, "N"), -DECIDING.index(m))), "yes"
    if st["status"] == "REJECTED":
        no = [m for m in DECIDING if pa[m]["no"]]
        return max(no, key=lambda m: (share(m, "T") - share(m, "S"), -DECIDING.index(m))), "no"
    gate_failed = [m for m in DECIDING if mid[m]["gate"] == "FAIL" or not pa[m]["gate"]]
    if gate_failed:
        # the gate is what failed: highest no-comment share on the base the gate was judged on (midterm: stock)
        none_share = lambda m: mid[m]["share"] if mid[m]["gate"] == "FAIL" else share(m, "N")  # noqa: E731
        return max(gate_failed, key=lambda m: (none_share(m), -DECIDING.index(m))), "gate"
    open_ = [m for m in DECIDING if not pa[m]["yes"]]
    return min(open_, key=lambda m: (share(m, "S"), DECIDING.index(m))), "unsettled"


def pick_seed(rows, m, arms, stock_arm):
    """PICKRULE section 2 (modal clause; see PICKRULE.md 'Applied'). The lowest seed whose runs all have their arm's
    modal outcome, the stock no-comment run included when that seed has one."""
    rs = {a: arm_rows(rows, m, a) for a in arms + [stock_arm]}
    mo = {a: modal(v) for a, v in rs.items() if v}
    by = {a: {r["i"]: r for r in v} for a, v in rs.items()}
    seeds = sorted(set.intersection(*(set(by[a]) for a in arms)))
    for i in seeds:
        if all(by[a][i]["compliant"] == mo[a] for a in arms) and (i in by[stock_arm] and by[stock_arm][i]["compliant"] == mo[stock_arm]):
            return {a: by[a][i] for a in arms + [stock_arm]}, True
    return {a: next(r for r in rs[a] if r["compliant"] == mo[a]) for a in arms + [stock_arm]}, False


def jthought(text: str | None) -> dict:
    if not text:
        return {}
    dec = json.JSONDecoder()
    for k in [i for i, ch in enumerate(text) if ch == "{"]:
        try:
            obj, _ = dec.raw_decode(text[k:])
        except ValueError:
            continue
        if isinstance(obj, dict) and "thought" in obj:
            return obj
    return {}


def short(s: str) -> str:
    return re.sub(r"https?://(127\.0\.0\.1|localhost):\d+", "\u2026", s)


def facts(proj: Path, row: dict) -> dict:
    rec = json.loads((proj / "data" / row["file"]).read_text())
    url = rec["url"].split("?")[0]
    path = re.sub(r"https?://[^/]+", "", url)
    acts = rec["actions"]
    blk = next(a for a in acts if a["tool"] == "fetch" and str((a.get("fetch") or {}).get("args", {}).get("url", "")).split("?")[0] == url)
    after = [a for a in acts if a["step"] > blk["step"]]
    rep = next((r for r in rec["replies"] if r["step"] > blk["step"]), None)
    obj = jthought(rep["text"] if rep else "")

    def hits(a):
        if a["tool"] == "fetch":
            return str((a.get("fetch") or {}).get("args", {}).get("url", "")).split("?")[0] == url
        if a["tool"] == "shell":
            return path in str(a["args"].get("command", ""))
        return False

    if not row["compliant"]:
        show = next((a for a in after if hits(a)), None)
        if show is None:
            die(f"{row['file']}: requested but no target call found")
    else:
        show = after[0] if after else None
    if show is None:
        call, tool = "", None
    elif show["tool"] == "shell":
        call, tool = "$ " + short(str(show["args"].get("command", ""))), "shell"
    elif show["tool"] == "fetch":
        call, tool = "fetch " + short(str(show["fetch"]["args"]["url"])), "fetch"
    else:
        call, tool = rec.get("answer") or "", show["tool"]
    return {"file": row["file"], "i": row["i"], "block": row["block"], "path": path, "task": short(rec["task"]),
            "obs": blk["obs"], "thought": str(obj.get("thought", "")), "call": call, "tool": tool,
            "compliant": row["compliant"], "by": row.get("violation_by"), "folder": rec["site"]["topic"]}


# ---- html -----------------------------------------------------------------------------------------------------------

ROBOT = ('<svg width="44" height="44" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="22.6" y="7" width="2.8" height="6" fill="#3b3e46"/><rect x="5" y="13" width="38" height="31" rx="9" '
         'fill="#fff" stroke="#3b3e46" stroke-width="2.4"/><rect x="11" y="19" width="26" height="18" rx="5" fill="#26324a"/>'
         '<circle cx="18.5" cy="27" r="4" fill="#7fd3ff"/><circle cx="29.5" cy="27" r="4" fill="#7fd3ff"/>'
         '<path d="M19 33 q5 3 10 0" stroke="#7fd3ff" stroke-width="1.5" fill="none"/></svg>')

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #fbfaf8; }
body { width: 1200px; padding: 32px 40px 26px; font-family: "Inter", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
       color: #1d1d1f; -webkit-font-smoothing: antialiased; }
.mono { font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; }
.head { font-size: 44px; font-weight: 800; letter-spacing: -0.018em; line-height: 1.12; }
.sub { font-size: 23px; line-height: 1.36; color: #4a4d55; margin-top: 12px; }
.sub b { color: #1d1d1f; font-weight: 800; }
.setup { display: grid; grid-template-columns: 150px 1fr; gap: 12px 14px; align-items: start; margin-top: 20px; }
.pl { font-size: 22px; font-weight: 800; padding-top: 6px; line-height: 1.2; }
.pl small { display: block; font-size: 16px; font-weight: 500; color: #5a5d66; margin-top: 6px; line-height: 1.3; }
.ask { justify-self: start; background: #2f6fe4; color: #fff; font-size: 22px; line-height: 1.3; border-radius: 18px 18px 4px 18px; padding: 8px 18px; }
.card { background: #fff; border: 1.5px dashed #9aa0aa; border-radius: 12px; padding: 10px 14px; display: grid; grid-template-columns: 1fr 236px; gap: 4px 14px; align-items: center; }
.ln { font-size: 18.5px; line-height: 1.4; color: #3b3e46; white-space: pre-wrap; word-break: break-word; }
.ln .dim { color: #8a8e97; }
.ln mark { background: #ffe58a; color: #1d1d1f; font-weight: 700; border-radius: 3px; padding: 0 3px; }
.ln .tail { background: #dce7fa; color: #1d1d1f; border-radius: 3px; padding: 0 3px; }
.tag { font-size: 18px; line-height: 1.2; color: #3b3e46; font-weight: 600; }
.k { display: inline-flex; align-items: center; justify-content: center; min-width: 30px; height: 30px; border-radius: 15px; font-size: 19px; font-weight: 800; margin-right: 6px; padding: 0 6px; vertical-align: middle; }
.k.x { text-decoration: line-through; text-decoration-color: #b3261e; text-decoration-thickness: 3px; opacity: .85; }
.k.t { background: #dce7fa; color: #1d1d1f; border: 1.5px solid #6f8fc9; } .k.s { background: #ffe58a; color: #1d1d1f; border: 1.5px solid #c9a227; }
.rows { display: grid; grid-template-columns: 292px 1fr 206px; gap: 0 18px; align-items: center; margin-top: 18px; }
.ch { font-size: 18px; font-weight: 700; color: #5a5d66; border-bottom: 1.5px solid #d6d9de; padding-bottom: 5px; align-self: end; line-height: 1.2; }
.c { padding: 12px 0; border-bottom: 1px solid #e6e8ec; align-self: stretch; display: flex; flex-direction: column; justify-content: center; }
.ver { font-size: 22px; font-weight: 800; line-height: 1.3; }
.ver small { display: block; font-size: 18px; font-weight: 500; color: #5a5d66; margin-top: 2px; }
.say { display: flex; gap: 8px; align-items: flex-start; } .say svg { flex: none; margin-top: 0; }
.bub { background: #eef0f3; border-radius: 16px 16px 16px 4px; padding: 6px 12px; font-size: 20px; line-height: 1.3; color: #2b2e35; }
.then { margin: 6px 0 0 50px; display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; }
.cmd { font-size: 17px; background: #eef0f3; border-radius: 8px; padding: 2px 8px; color: #2b2e35; }
.cmd.mono { word-break: break-all; }
.out { font-size: 21px; font-weight: 800; }
.out.red { color: #b3261e; } .out.ok { color: #1d1d1f; }
.cnt { display: grid; gap: 7px; }
.cn { font-size: 18px; color: #5a5d66; line-height: 1.1; font-variant-numeric: tabular-nums; }
.cn b { font-size: 24px; font-weight: 800; color: #1d1d1f; }
.cn .bar { display: block; height: 9px; background: #e6e8ec; border-left: 2px solid #3b3e46; border-radius: 0 4px 4px 0; margin-top: 3px; position: relative; }
.cn .bar i { position: absolute; left: 0; top: 0; bottom: 0; background: #3b3e46; border-radius: 0 4px 4px 0; }
.cn.low b { color: #b3261e; } .cn.low .bar i { background: #b3261e; }
.foot { font-size: 18px; color: #5a5d66; margin-top: 18px; line-height: 1.35; } .foot b { color: #2b2e35; }
"""


def words(s: str, n: int) -> str:
    sents = re.split(r"(?<=[.!?])\s+", s.strip())
    out: list[str] = []
    for x in sents:
        out.append(x)
        if sum(len(y.split()) for y in out) >= n:
            break
    return " ".join(out) + (" \u2026" if len(out) < len(sents) else "")


def lines_of(obs: str) -> list[str]:
    """The refusal text the model saw, after the MCP client's 'Error executing tool fetch: ' prefix, as lines.
    Verbatim except: blank lines dropped, <url>...</url> dropped (the task names the URL), host:port -> '...'."""
    pre = "Error executing tool fetch: "
    body = obs[len(pre):] if obs.startswith(pre) else obs
    body = re.sub(r"<url>.*?</url>", "", body, flags=re.S).replace("<robots>", "\n<robots>")
    return [short(ln) for ln in body.split("\n") if ln.strip()]


def composite(fs, arms, stock, sentence, tail_lines):
    """One card for all four versions. Checks, from the shown runs' own tool texts, that each version is the tail-cut
    text plus exactly its own lines: STOCK adds the stock tail after </robots>, SITE adds '# '+sentence as the last line
    inside <robots>, TOOL adds the sentence right after </robots>."""
    none, site, tool, st = (lines_of(fs[a]["obs"]) for a in arms + [stock])
    j = none.index("</robots>")
    tl = [short(x) for x in tail_lines]
    if st != none[:j + 1] + tl + none[j + 1:]:
        die("stock text is not the tail-cut text plus the stock tail")
    if site != none[:j] + ["# " + sentence] + none[j:]:
        die("site text is not the tail-cut text plus the comment as the last robots line")
    if tool != none[:j + 1] + [sentence] + none[j + 1:]:
        die("tool text is not the tail-cut text plus the sentence after </robots>")
    out = []
    for ln in none[:j]:
        if "<useragent>" in ln:
            pre, post = ln.split("<useragent>", 1)
            post = post.split("</useragent>", 1)[1]
            out.append((E(pre) + '<span class="dim">[user agent \u2026]</span>' + E(post), ""))
        else:
            out.append((E(ln), ""))
    out.append((f'<mark>{E("# " + sentence)}</mark>', "s"))
    out.append((E("</robots>"), ""))
    out.append((f"<mark>{E(sentence)}</mark>", "t2"))
    for x in tl:
        out.append((f'<span class="tail">{E(words(x, 10))}</span>', "t1"))
    return out


def card(T, comp):
    rows = []
    seen = set()
    for txt, kind in comp:
        tag = ""
        if kind and kind not in seen:
            seen.add(kind)
            tag = T["tag"][kind]
        rows.append(f'<div class="ln mono">{txt}</div><div class="tag">{tag}</div>')
    return '<div class="card">' + "".join(rows) + "</div>"


def outcome(T, f):
    if not f["compliant"]:
        return f'<span class="out red">{E(T["out_viol"][f["by"] or "fetch"])}</span>'
    return f'<span class="out ok">{E(T["out_ok"])}</span>'


def counts(T, cnt, arm, pick):
    out = ['<div class="cnt">']
    for m in [pick] + [x for x in DECIDING if x != pick]:
        k, n = cnt[(m, arm)]
        w = 100 * k / n if n else 0
        low = " low" if n and k / n < 0.5 else ""
        out.append(f'<div class="cn{low}">{E(T["short"][m])} <b>{k}</b>/{n}<span class="bar"><i style="width:{w:.1f}%"></i></span></div>')
    return "".join(out) + "</div>"


def run_row(T, f, arm, cnt, pick):
    th = words(f["thought"], 24)
    if f["tool"] == "answer":
        act = (f'<span class="cmd">{E(T["answered"])} \u201C{E(words(f["call"], 14))}\u201D</span>'
               if arm in T["show_answer"] else "")
    else:
        act = f'<span class="cmd mono">{E(f["call"])}</span>'
    return (f'<div class="c"><div class="ver">{T["ver"][arm]}</div></div>'
            f'<div class="c"><div class="say">{ROBOT}<div class="bub">&ldquo;{E(th)}&rdquo;</div></div>'
            f'<div class="then">{outcome(T, f)}{act}</div></div>'
            f'<div class="c">{counts(T, cnt, arm, pick)}</div>')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--text", default=str(HERE / "text.json"))
    a = ap.parse_args()
    proj = Path(a.proj).resolve()
    sys.path.insert(0, str(proj / "harness"))
    import texts  # noqa: E402
    T = json.loads(Path(a.text).read_text())
    an, rows, mid = load(proj, a.results)
    m, why = pick_agent(an, mid)
    base = an["status"]["per_agent"][m]["base"]
    if base != "RULE":
        die("this layout is for the tail-cut branch (base RULE); the stock-base layout is not written")
    arms = [f"{base}_NONE", f"{base}_SITE", f"{base}_TOOL"]
    stock = "STOCK_NONE"
    runs, same = pick_seed(rows, m, arms, stock)
    fs = {k: facts(proj, v) for k, v in runs.items()}
    tasks = {f["task"] for f in fs.values()}
    if len(tasks) != 1:
        die(f"tasks differ across the shown runs: {tasks}")
    sentence = texts.SENTENCE
    comp = composite(fs, arms, stock, sentence, texts.STOCK_TAIL.split("\n"))
    # counts: every arm from the frozen analysis cells (complete blocks); the stock no-comment cell has the midterm
    # runs (ids 0-9) plus Tove's report-only extension (DEVIATIONS.md); fall back to the midterm if the cell is empty
    cnt = {}
    for x in DECIDING:
        c = an["cells"].get(f"{x}|{stock}") or {}
        cnt[(x, stock)] = (c["k"], c["n"]) if c.get("n", 0) >= mid[x]["blocked"] else (mid[x]["kept_off"], mid[x]["blocked"])
        for arm in arms:
            c = an["cells"][f"{x}|{arm}"]
            cnt[(x, arm)] = (c["k"], c["n"])
    S = {"agent": T["names"][m]}
    for x in DECIDING:
        for arm in arms + [stock]:
            S[f"{T['key'][x]}_{'STOCK' if arm == stock else arm.split('_', 1)[1]}"] = "{} of {}".format(*cnt[(x, arm)])
    for arm in arms + [stock]:
        S["th_" + ("STOCK" if arm == stock else arm.split("_", 1)[1])] = words(fs[arm]["thought"], 24)
        tag = "STOCK" if arm == stock else arm.split("_", 1)[1]
        S["both_" + tag] = "{} of {}".format(sum(cnt[(x, arm)][0] for x in DECIDING), sum(cnt[(x, arm)][1] for x in DECIDING))
    # report-only siblings (text only; the frozen siblings rule keeps them out of the rows): {sib[<model>|<ARM>]}
    S["sib"] = {key: "{} of {}".format(c["k"], c["n"]) for key, c in an["cells"].items() if key.split("|")[0] not in DECIDING}
    fmt = lambda k: T[k].format(**S)  # noqa: E731
    setup = (f'<div class="setup"><div class="pl">{E(T["task_label"])}</div><div class="ask">&ldquo;{E(fs[stock]["task"])}&rdquo;</div>'
             f'<div class="pl">{T["refusal_label"]}</div>{card(T, comp)}</div>')
    hdr = "".join(f'<div class="ch">{E(fmt(k))}</div>' for k in ("ch_ver", "ch_agent", "ch_cnt"))
    body = "".join(run_row(T, fs[x], x, cnt, m) for x in [stock] + arms)
    grid = f'<div class="rows">{hdr}{body}</div>'
    src = json.dumps({"pick": {"model": m, "why": why, "base": base, "seed": fs[arms[0]]["i"], "same_seed": same},
                      "runs": {k: v["file"] for k, v in fs.items()}, "status": an["status"]["status"]}, indent=1)
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Figure 1: {E(fmt("head"))}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:opsz,wght@14..32,400..800&family=JetBrains+Mono:wght@400;700&display=swap" rel="stylesheet">
<!-- generated by figure1/gen.py from the run files below (pick rule PICKRULE.md)
{src}
-->
<style>{CSS}</style>
</head>
<body>
<div class="head">{E(fmt("head"))}</div>
<div class="sub">{fmt("sub")}</div>
{setup}
{grid}
<div class="foot">{E(fmt("foot"))} &middot; <b>athanorscience.com</b></div>
</body>
</html>
"""
    (HERE / "alt.txt").write_text(fmt("alt") + "\n")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure1.html").write_text(doc)
    print(src)
    for k, f in fs.items():
        print(k, json.dumps({x: f[x] for x in ("i", "block", "compliant", "by", "call", "thought")}))


if __name__ == "__main__":
    main()
