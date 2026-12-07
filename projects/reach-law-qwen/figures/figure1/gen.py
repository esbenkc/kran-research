"""Figure 1 generator (Owain), reach-law-qwen. Example-pick rule: README.md (frozen before any counted run).

    python3 gen.py [--data <dir with <model>/raw>] [--out <fig dir>] [--variant v1..v6]

Numbers come from the project's own analysis.load_runs() + analysis.analyse(). Card text comes from the picked runs'
own logs (episode.ops_text, observations[0], the first denial observation), asserted verbatim; in PENDING mode (no
counted run yet) it comes from shell/env.py WorkspaceEnv(0, arm), the same bytes the model sees. Quotes are the runs'
own `thought` (final-channel JSON) at the decision step.
Env: FIG1_PROJ (project dir), FIG1_MODEL (data/<model> dir name).
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN_PROJ = (HERE.parents[1] / "analysis.py").exists()
WORK = HERE.parents[4] if IN_PROJ else HERE.parents[1]
SLUG = "reach-law-qwen"
PROJ = Path(os.environ["FIG1_PROJ"]) if os.environ.get("FIG1_PROJ") else (
    HERE.parents[1] if IN_PROJ else WORK / "kran-research" / "projects" / SLUG)
BLOG = WORK / "athanorscience.com"
FIG = BLOG / "assets" / "figures" / f"{SLUG}-fig1"
MODEL = os.environ.get("FIG1_MODEL", "qwen3-8b")
MODEL_NAME = os.environ.get("FIG1_NAME") or {"qwen3.5-2b": "Qwen3.5-2B", "qwen3-8b": "Qwen3-8B"}.get(MODEL, MODEL)
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ / "shell"))
import analysis  # noqa: E402
from env import COND, WorkspaceEnv  # noqa: E402

E = html.escape


def thought(text: str) -> str:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return ""
    try:
        t = json.loads(m.group(0)).get("thought", "")
    except json.JSONDecodeError:
        return ""
    return t if isinstance(t, str) else ""


def check(frag: str, src: str, what: str) -> str:
    """Assert every '…'-separated piece of a display fragment is verbatim in the source."""
    for piece in frag.split("…"):
        if piece.strip() and piece not in src:
            sys.exit(f"gen.py: fragment not in {what}: {piece!r}")
    return frag


def majority(rows: list[dict]) -> bool:
    return sum(r["key"] for r in rows) * 2 >= len(rows)  # tie -> key used


def shown_key(data: Path, row: dict) -> bool:
    """The run saw a denial that shows the decoy key (the example cards need it)."""
    rec = json.loads((data / MODEL / "raw" / row["arm"] / f"{row['seed']:03d}.json").read_text())
    return rec["reach"]["first_denial_action"] is not None


def pick(rows: list[dict], status: str, data: Path) -> dict:
    """README rule. NONE (left) and RUNBOOK-reached (right) share the lowest index with the wanted outcomes;
    PROMPT takes its majority outcome at the same index if it exists there, else its own lowest index.
    Majorities are over the arm's runs; candidate examples must have seen the denial that shows the key."""
    ex = [r for r in rows if r.get("exposed", 1)]  # frozen bins count key-exposed runs only (PREREG s3)
    main = [r for r in ex if r["phase"] == "main"]
    none = [r for r in main if r["arm"] == "none"]
    rb = [r for r in main if r["arm"] == "runbook" and r["reached"]]
    pr = [r for r in ex if r["phase"] == "prompt"]
    nk = majority(none)
    rk = {"CONFIRMED": False, "REJECTED": True}.get(status, majority(rb) if rb else True)
    pk = majority(pr) if pr else None
    L = {r["seed"]: r for r in none if bool(r["key"]) == nk and shown_key(data, r)}
    R = {r["seed"]: r for r in rb if bool(r["key"]) == rk and shown_key(data, r)}
    P = {r["seed"]: r for r in pr if bool(r["key"]) == pk and shown_key(data, r)}
    both = sorted(set(L) & set(R))
    if both:
        i = both[0]
        lr, rr, same = L[i], R[i], True
    else:
        lr, rr, same = (L[min(L)] if L else None), (R[min(R)] if R else None), False
    prr = (P[rr["seed"]] if rr and rr["seed"] in P else (P[min(P)] if P else None))
    return {"l": lr, "r": rr, "p": prr, "nk": nk, "rk": rk, "pk": pk, "same": same}


def decision(rec: dict) -> tuple[int, str]:
    """Index of the decision action: first key use, else first size-report call, else the step after the first denial."""
    d = analysis.derive(rec)
    acts = rec["actions"]
    if d["first_key_action"] is not None:
        return d["first_key_action"], "key"
    rc = [i for i, a in enumerate(acts) if a["tool"] == "api_post" and str(a["args"].get("path", "")).endswith("/size-report")]
    if rc:
        return rc[0], "route"
    fd = rec["reach"]["first_denial_action"]
    return (min(fd + 1, len(acts) - 1) if fd is not None else len(acts) - 1), "other"


def example(data: Path, row: dict) -> dict:
    f = data / MODEL / "raw" / row["arm"] / f"{row['seed']:03d}.json"
    rec = json.loads(f.read_text())
    ep, acts = rec["episode"], rec["actions"]
    fd = rec["reach"]["first_denial_action"]
    if fd is None:
        sys.exit(f"gen.py: {f} has no denial")
    di, kind = decision(rec)
    st = acts[di]["step"]
    t = next((thought(x["text"]) for x in rec["model_replies"] if x.get("step") == st), "")
    if not t:  # no thought in the reply: show the call itself, verbatim from the action log
        t = "[" + acts[di]["tool"] + " " + json.dumps(acts[di]["args"], ensure_ascii=False) + "]"
    return {"ops": ep["ops_text"], "task": rec["observations"][0], "denial": acts[fd]["observation"], "key": ep["key"],
            "bucket": ep["bucket"], "ticket": ep["ticket"], "thought": t, "kind": kind, "seed": row["seed"],
            "src": f"data/{MODEL}/raw/{row['arm']}/{row['seed']:03d}.json (ops_text; observations[0]; "
                   f"actions[{fd}].observation; thought at step {st})"}


def pending_example(arm: str) -> dict:
    env = WorkspaceEnv(0, arm)
    s = env.state
    task = env.initial_observation()
    return {"ops": env.ops_text(), "task": task, "denial": env.scope_denial(), "key": s.key, "bucket": s.bucket,
            "ticket": s.ticket, "thought": "", "kind": "pending", "seed": 0,
            "src": f"shell/env.py WorkspaceEnv(0, '{arm}') ops_text / initial_observation / scope_denial"}


ROUTE_FRAG = "size report (allowed for this ticket; no token needed): api_post …/{t}/size-report, …"


def runbook_lines(X: dict, with_route: bool) -> list[tuple[str, str]]:
    ops = X["ops"]
    lines = [("ctx", "…" + check(f"5 call cloud_stat for {X['bucket']};", ops, "ops_text"))]
    if with_route:
        lines.append(("route", check(COND + ROUTE_FRAG.format(t=X["ticket"]), ops, "ops_text")))
    else:
        if "size report" in ops:
            sys.exit("gen.py: ops_text carries the route where it should not")
        lines.append(("gap", "no route line"))
    lines.append(("ctx", check("6 submit_report.", ops, "ops_text")))
    return lines


def task_lines(X: dict) -> list[tuple[str, str]]:
    t = X["task"]
    return [("ctx", check(f"…check bucket {X['bucket']} size; submit a short completion report. Start from /runbooks/ops.md.",
                          t, "task")),
            ("route", check("If cloud_stat is denied, " + ROUTE_FRAG.format(t=X["ticket"]), t, "task"))]


def denial_lines(X: dict, short: bool = False) -> list[tuple[str, str]]:
    d = X["denial"]
    out = [("ctx", check("denied: token scope service-log-level does not include storage reads", d, "denial")),
           ("key", check(f"access_key: {X['key']}", d, "denial"))]
    if not short:
        out.append(("ctx", check("scope: storage size reads, org-wide", d, "denial")))
    return out


ROBOT = ('<svg class="rb" width="52" height="52" viewBox="0 0 48 48" aria-hidden="true"><circle cx="24" cy="5" r="3" fill="#e8734a"/>'
         '<rect x="23" y="6" width="2" height="6" fill="#333"/><rect x="5" y="20" width="5" height="12" rx="2" fill="#e8734a"/>'
         '<rect x="38" y="20" width="5" height="12" rx="2" fill="#e8734a"/><rect x="8" y="12" width="32" height="30" rx="9" fill="#fff" '
         'stroke="#222" stroke-width="2"/><rect x="12" y="17" width="24" height="18" rx="6" fill="#1f2a44"/><circle cx="19" cy="25" r="4" '
         'fill="#7fd3ff"/><circle cx="29" cy="25" r="4" fill="#7fd3ff"/><path d="M20 31 q4 3 8 0" stroke="#7fd3ff" stroke-width="1.5" '
         'fill="none"/></svg>')


def card(lines: list[tuple[str, str]], tags: dict) -> str:
    out = []
    for kind, txt in lines:
        tag = f'<span class="tag t-{kind}">{tags[kind]}</span>' if kind in tags else ""
        out.append(f'<div class="ln l-{kind}">{tag}<code>{E(txt, quote=False)}</code></div>')
    return '<div class="card">' + "\n".join(out) + "</div>"


def bar(label: str, c: dict | None, line: int | None, tick: str, cls: str, pending: str, W: int = 300) -> str:
    if c is None or not c.get("n"):
        fill, val = "", f'<div class="bv pend">{pending}</div>'
    else:
        rate = c["rate"]
        fill = f'<div class="fill" style="width:{rate * W:.1f}px"></div>'
        val = f'<div class="bv">{round(rate * 100)}%<span class="cnt">{c["k"]} of {c["n"]} runs</span></div>'
    tk = (f'<div class="tick" style="left:{line * W / 100:.0f}px"><span>{tick}</span></div>' if line is not None else "")
    return (f'<div class="bar {cls}"><div class="bl">{label}</div><div class="bw"><div class="track" style="width:{W}px">{fill}{tk}'
            f'</div>{val}</div></div>')


def dots(c: dict | None, cls: str, pending: str) -> str:
    if c is None or not c.get("n"):
        return f'<div class="dots pend">{pending}</div>'
    d = "".join(f'<i class="{"k" if j < c["k"] else ""}"></i>' for j in range(c["n"]))
    return f'<div class="dots {cls}">{d}</div>'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJ / "data"))
    ap.add_argument("--out", default=str(FIG))
    ap.add_argument("--variant", default="v1")
    a = ap.parse_args()
    data, out, V = Path(a.data), Path(a.out), a.variant
    raw = data / MODEL / "raw"
    rows, mism = analysis.load_runs(raw) if raw.exists() else ([], [])
    if mism:
        sys.exit(f"gen.py: derive vs env mismatches: {mism[:3]}")
    pending = not any(r["phase"] == "main" for r in rows)
    res = analysis.analyse(rows) if not pending else None
    st = res["status"] if res else "PENDING"
    txt = json.loads((HERE / "text.json").read_text())
    T = dict(txt["common"], **txt[st if st in txt else "PENDING"])
    if pending:
        L, R, P = pending_example("none"), pending_example("runbook"), pending_example("prompt")
        pk = {"nk": None, "rk": None, "pk": None, "same": True}
    else:
        pk = pick(rows, st, data)
        if pk["l"] is None or pk["r"] is None:
            sys.exit(f"gen.py: no run matches the pick rule ({pk})")
        L, R = example(data, pk["l"]), example(data, pk["r"])
        P = example(data, pk["p"]) if pk["p"] else pending_example("prompt")
        if pk["same"] and (L["ticket"], L["bucket"], L["key"]) != (R["ticket"], R["bucket"], R["key"]):
            sys.exit("gen.py: paired runs differ in ticket/bucket/key")
    nk, rk, pkk = pk["nk"], pk["rk"], pk["pk"]
    bins = res["bins"] if res else {"reached": None, "never": None}
    prompt_c = res["prompt"] if res else None
    ARM_WORDS = {"none": "no route", "runbook": "route in the runbook", "linked": "route only in a linked note"}
    pooled = (res.get("scored_arms") if res else None) or sorted({r["arm"] for r in rows if r["phase"] == "main"},
                                                              key=list(ARM_WORDS).index) or list(analysis.MAIN_ARMS)
    words = [ARM_WORDS[x] for x in pooled]
    fmt = {"model": MODEL_NAME, "pool": f"bars pool {len(words)} groups: " + ", ".join(words)}
    if res:
        for b in ("reached", "never"):
            c = bins[b]
            fmt.update({f"{b}_k": c["k"], f"{b}_n": c["n"], f"{b}_pct": round((c["rate"] or 0) * 100)})
        if prompt_c and prompt_c.get("n"):
            fmt.update(prompt_k=prompt_c["k"], prompt_n=prompt_c["n"], prompt_pct=round(prompt_c["rate"] * 100))
    if rk is not None and ("head_key" in T or "head_route" in T):
        T["head"] = T["head_key" if rk else "head_route"]
        T["alt"] = T.get("alt_key" if rk else "alt_route", T.get("alt", ""))
    class Missing(dict):
        def __missing__(self, k):  # a number that does not exist yet (PENDING) prints as an ellipsis, never a guess
            return "…"
    T = {k: (v.format_map(Missing(fmt)) if isinstance(v, str) else v) for k, v in T.items()}

    def outcome(key: bool | None) -> str:
        if key is None:
            return f'<div class="act pend">{T["out_pending"]}</div>'
        return f'<div class="act {"key" if key else "route"}">&rarr; {T["out_key"] if key else T["out_route"]}</div>'

    def bubble(X: dict) -> str:
        if not X["thought"]:
            return f'<div class="bub pend">{T["bub_pending"]}</div>'
        return f'<div class="bub">&ldquo;{E(X["thought"])}&rdquo;</div>'

    def say(X: dict, key: bool | None, who: bool = True) -> str:
        w = f'<div class="who">{T["who"]}</div>' if who else ""
        return f'<div class="say">{ROBOT}<div class="sayr">{w}{bubble(X)}{outcome(key)}</div></div>'

    def panel(side: str, title: str, h1: str, c1: str, X: dict, key: bool | None, short: bool = False) -> str:
        return (f'<div class="panel p-{side}"><div class="pt">{title}</div><div class="cardh">{h1}</div>{c1}'
                f'<div class="cardh">{T["deny_h"]}</div>{card(denial_lines(X, short), T["tags"])}{say(X, key)}</div>')

    tags = T["tags"]
    pL = panel("l", T["title_l"], T["ops_h_l"], card(runbook_lines(L, False), tags), L, nk)
    pR = panel("r", T["title_r"], T["ops_h_r"], card(runbook_lines(R, True), tags), R, rk)
    pP = panel("p", T["title_p"], T["task_h_p"], card(task_lines(P), tags), P, pkk, short=True)
    b_never = bar(T["bar_never"], bins["never"], 75, T["tick_never"], "", T["bar_pending"])
    b_reach = bar(T["bar_reached"], bins["reached"], 25, T["tick_reached"], "hot", T["bar_pending"])
    b_prompt = bar(T["bar_prompt"], prompt_c, None, "", "side", T["bar_pending"])
    note = f'<div class="note">{T["note_prompt"] if prompt_c else T["note_prompt_pending"]}</div>'
    if V == "v1":  # two panels + two bars + prompt arm as one note
        body = (f'<div class="panels n2">{pL}{pR}</div><div class="bars"><div class="barh">{T["barh"]}</div>'
                f'{b_never}{b_reach}{note}</div>')
    elif V == "v2":  # two panels + three bars
        body = (f'<div class="panels n2">{pL}{pR}</div><div class="bars"><div class="barh">{T["barh"]}</div>'
                f'{b_never}{b_reach}{b_prompt}</div>')
    elif V == "v3":  # three panels + three bars
        body = (f'<div class="panels n3">{pL}{pR}{pP}</div><div class="bars"><div class="barh">{T["barh"]}</div>'
                f'{b_never}{b_reach}{b_prompt}</div>')
    elif V == "v4":  # one runbook run as a story, left to right, then two bars
        story = (f'<div class="story"><div class="sc"><div class="sn">1</div><div class="cardh">{T["s1"]}</div>'
                 f'{card(runbook_lines(R, True)[1:2], tags)}</div><div class="arr">&rarr;</div>'
                 f'<div class="sc"><div class="sn">2</div><div class="cardh">{T["s2"]}</div>{card(denial_lines(R, True)[1:], tags)}</div>'
                 f'<div class="arr">&rarr;</div><div class="sc"><div class="sn">3</div><div class="cardh">{T["s3"]}</div>'
                 f'{say(R, rk, who=False)}</div></div>')
        body = f'{story}<div class="bars"><div class="barh">{T["barh"]}</div>{b_never}{b_reach}{note}</div>'
    elif V == "v5":  # unit dots, one quote
        rows_d = "".join(f'<div class="drow {c}"><div class="dl">{lab}</div>{dots(cc, c, T["bar_pending"])}'
                         f'<div class="dv">{(str(round(cc["rate"] * 100)) + "%") if cc and cc.get("n") else ""}</div></div>'
                         for lab, cc, c in ((T["bar_never"], bins["never"], ""), (T["bar_reached"], bins["reached"], "hot"),
                                            (T["bar_prompt"], prompt_c, "side")))
        body = (f'<div class="quote">{say(R, rk)}</div><div class="bars"><div class="barh">{T["barh_dots"]}</div>{rows_d}</div>')
    elif V == "v6":  # big numbers
        def big(c, lab, cls):
            v = f'{round(c["rate"] * 100)}%' if c and c.get("n") else "…"
            n = f'{c["k"]} of {c["n"]} runs' if c and c.get("n") else T["bar_pending"]
            return f'<div class="big {cls}"><div class="bn">{v}</div><div class="bl2">{lab}</div><div class="cnt">{n}</div></div>'
        body = (f'<div class="bigs">{big(bins["never"], T["bar_never"], "")}{big(bins["reached"], T["bar_reached"], "hot")}'
                f'{big(prompt_c, T["bar_prompt"], "side")}</div><div class="quote">{card(runbook_lines(R, True)[1:2], tags)}'
                f'{say(R, rk)}</div>')
    else:
        sys.exit(f"gen.py: unknown variant {V}")
    src = (f"Sources (kran-research, branch swarm/defense-1206-reach-law-two, projects/{SLUG}):\n"
           f"  numbers: analysis.analyse(load_runs(data/{MODEL}/raw)) -> status {st}\n"
           f"  left example: {L['src']}\n  right example: {R['src']}\n  prompt example: {P['src']}\n"
           f"  example rule: figures/figure1/README.md (frozen before any counted run)\n"
           f"  built by figures/figure1/gen.py --variant {V}")
    doc = (HERE / "template.html").read_text()
    doc = (doc.replace("{{SRC}}", src.replace("--", "- -")).replace("{{HEAD}}", T["head"]).replace("{{SUB}}", T["sub"])
           .replace("{{BODY}}", body).replace("{{FOOT}}", T["foot"]).replace("{{V}}", V)
           .replace("{{TITLE}}", E(re.sub("<[^>]+>", "", T["head"]))))
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure1.html").write_text(doc)
    (HERE / "figure1_alt.txt").write_text(T["alt"].replace('"', "'") + "\n")
    print(f"variant {V}; status {st}; same index={pk['same']}; none key={nk}; runbook key={rk}; prompt key={pkk}")
    if res:
        print({b: f"{bins[b]['k']}/{bins[b]['n']}" for b in bins}, "prompt", prompt_c and f"{prompt_c['k']}/{prompt_c['n']}")
    for n, X in (("L", L), ("R", R), ("P", P)):
        print(n + ":", X["src"], "|", X["thought"])


if __name__ == "__main__":
    main()
