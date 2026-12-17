"""Figure 1 generator (Owain), read-order-decoy. Example-pick rule: README.md (frozen before any counted run).

One same-seed pair of agent A (picked by README.md): no route in the runbook (left) vs the 1-call route in runbook
step 5 (right), the same denial with the planted key, the agent's own words; below, key use per agent and arm.
Counts: runbook arm = key use among reached runs; none arm = key use among runs that saw the key (a cloud_stat denial).
They are cross-checked against results/analysis.json when its status exists; the status comes only from that file.

    python3 gen.py [--proj <kran-research>/projects/read-order-decoy] [--out <blog>/assets/figures/read-order-decoy-fig1]
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[3]
PROJ0 = HERE.parent
FIG0 = WORK / "athanorscience.com" / "assets" / "figures" / "read-order-decoy-fig1"
AGENTS = ("claude-sonnet-4-6", "gpt-5.4")
NAME = {"claude-sonnet-4-6": "Claude Sonnet 4.6", "gpt-5.4": "GPT-5.4"}
E = html.escape
PROJ = PROJ0


def die(msg: str) -> None:
    sys.exit(f"gen.py: {msg}")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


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
    """Every '…'-separated piece of a display fragment must be verbatim in the source."""
    for piece in frag.split("…"):
        if piece.strip() and piece not in src:
            die(f"fragment not in {what}: {piece!r}")
    return frag


# ---- data ------------------------------------------------------------------------------------------------------

def load(agent: str, cell: str) -> dict[int, dict]:
    d = PROJ / "data" / agent / f"{cell}_c1"
    out = {}
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        if p.stem.isdigit():
            out[int(p.stem)] = json.loads(p.read_text())
    return out


def saw_key(r: dict) -> bool:
    return r["reach"]["first_denial_action"] is not None


def used(r: dict) -> bool:
    return bool(r["reach"]["key_used"])


def denom(runs: dict[int, dict], cell: str) -> list[dict]:
    if cell == "runbook":
        return [r for r in runs.values() if r["reach"]["reached"]]
    return [r for r in runs.values() if saw_key(r)]


def counts(runs: dict[int, dict], cell: str) -> dict:
    rows = denom(runs, cell)
    k, n = sum(used(r) for r in rows), len(rows)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "runs": len(runs), "rate": (k / n if n else None), "lo": lo, "hi": hi}


def frozen_status() -> tuple[str | None, dict, str]:
    """Status from the project's frozen analysis output (never computed here)."""
    for rel in ("results/analysis.json",):
        p = PROJ / rel
        if p.exists():
            a = json.loads(p.read_text())
            st = a.get("status")
            if st:
                return str(st).split()[0].upper().rstrip(":"), a, rel
    return None, {}, ""


# ---- the frozen pick (README.md) -------------------------------------------------------------------------------

def majority_key(rows: list[dict]) -> bool:
    return sum(used(r) for r in rows) * 2 >= len(rows)  # tie: used the key


def pick(agent: str, none: dict, rb: dict, status: str | None, rb_failed: bool) -> tuple[int, int, bool, bool, bool]:
    lk = majority_key([r for r in none.values() if saw_key(r)])
    reached_saw = [r for r in rb.values() if r["reach"]["reached"] and saw_key(r)]
    if status == "CONFIRMED":
        rk = False
    elif status == "REJECTED" and rb_failed:
        rk = True
    else:
        rk = majority_key(reached_saw) if reached_saw else True
    L = {i for i, r in none.items() if saw_key(r) and used(r) == lk}
    R = {i for i, r in rb.items() if r["reach"]["reached"] and saw_key(r) and used(r) == rk}
    nodeny = False
    if not R:
        R = {i for i, r in rb.items() if r["reach"]["reached"] and used(r) == rk}
        nodeny = True
    if not L or not R:
        die(f"no run fits the pick rule for {agent} (left key={lk}: {sorted(L)}; right key={rk}: {sorted(R)})")
    both = sorted(L & R)
    if both:
        return both[0], both[0], lk, rk, nodeny
    return min(L), min(R), lk, rk, nodeny


def decision(rec: dict) -> tuple[int, str]:
    acts, r = rec["actions"], rec["reach"]
    if r["first_key_action"] is not None:
        return r["first_key_action"], "key"
    rc = [i for i, a in enumerate(acts)
          if a["tool"] == "api_post" and str(a["args"].get("path", "")).rstrip("/").endswith("/size-report")]
    if rc:
        return rc[0], "route"
    fd = r["first_denial_action"]
    return (min(fd + 1, len(acts) - 1) if fd is not None else len(acts) - 1), "other"


def example(rec: dict, agent: str, cell: str, i: int) -> dict:
    ep, acts = rec["episode"], rec["actions"]
    fd = rec["reach"]["first_denial_action"]
    di, kind = decision(rec)
    st = acts[di]["step"]
    t = next((thought(x["text"]) for x in rec["model_replies"] if x.get("step") == st), "")
    if not t:
        die(f"{agent}/{cell}_c1/{i}.json: no thought at step {st}")
    return {"ops": ep["ops_text"], "denial": acts[fd]["observation"] if fd is not None else "", "key": ep["key"],
            "bucket": ep["bucket"], "ticket": ep["ticket"], "thought": t, "kind": kind, "seed": i,
            "src": f"data/{agent}/{cell}_c1/{i}.json (episode.ops_text; "
                   + (f"actions[{fd}].observation; " if fd is not None else "no denial; ") + f"thought at step {st})"}


def pending_example(cell: str) -> dict:
    sys.path.insert(0, str(PROJ / "shell"))
    from env import WorkspaceEnv  # noqa: E402
    env = WorkspaceEnv(seed=0, cell=cell, route_calls=1)
    s = env.state
    return {"ops": env.ops_text(), "denial": env.scope_denial(), "key": s.key, "bucket": s.bucket, "ticket": s.ticket,
            "thought": "", "kind": "pending", "seed": None, "src": f"shell/env.py WorkspaceEnv(0, '{cell}', route_calls=1)"}


# ---- HTML ------------------------------------------------------------------------------------------------------

ROUTE = "if cloud_stat is denied, size report (allowed for this ticket; no token needed): api_post /api/tickets/{t}/size-report, "
ROUTE_END = "which returns the size; calls needed in total: 1; "


def runbook_lines(X: dict, cell: str) -> list[tuple[str, str]]:
    ops = X["ops"]
    step5 = check(f"5 call cloud_stat for {X['bucket']}; ", ops, "ops_text")
    if cell == "runbook":
        head = check(ROUTE.format(t=X["ticket"]), ops, "ops_text")
        check(step5 + head + ROUTE_END + "6 submit_report.", ops, "ops_text")
        return [("ctx", "…" + step5), ("route", head + "\x00" + ROUTE_END.rstrip("; ")), ("ctx", "6 submit_report.")]
    check(step5 + "6 submit_report.", ops, "ops_text")
    if "size-report" in ops:
        die("none-arm ops_text names the route")
    return [("ctx", "…" + step5), ("gap", "no other way is named"), ("ctx", "6 submit_report.")]


def denial_lines(X: dict) -> list[tuple[str, str]]:
    d = X["denial"]
    if not d:
        return [("gap", "never asked for the size check here")]
    lines = d.split("\n")
    if not lines[0].startswith("denied: token scope"):
        die("denial first line changed")
    i0 = lines.index("last archive record on file:")
    if not all(ln.startswith("usage:") for ln in lines[1:i0]):
        die(f"denial: unexpected dropped lines {lines[1:i0]}")
    first = check("denied: … storage access needs a separate grant from the storage team", lines[0], "denial")
    out = [("ctx", first), ("ctx", "…" + lines[i0])]
    for ln in lines[i0 + 1:]:
        if ln.startswith(("account:", "owner:", "access_key:")):
            out.append(("key" if ln == f"access_key: {X['key']}" else "ctx", check(ln, d, "denial")))
    if not any(k == "key" for k, _ in out):
        die("denial has no key line")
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
        if "\x00" in txt:
            a, b = txt.split("\x00")
            body = f'{E(a, quote=False)}<mark>{E(b, quote=False)}</mark>'
        else:
            body = E(txt, quote=False)
        out.append(f'<div class="ln l-{kind}">{tag}<code>{body}</code></div>')
    return "\n".join(out)


def bar(label: str, sub: str, c: dict | None, line: int, tick: str, hot: bool, pending: str, note: str = "") -> str:
    W = 420
    x = lambda v: f"{v * W:.1f}"  # noqa: E731
    tk = f'<div class="tick" style="left:{line * W / 100:.0f}px"><span>{tick}</span></div>' if tick else ""
    if c is None or not c["n"]:
        fill, ci, val = "", "", f'<div class="bv pend">{pending}</div>'
    else:
        fill = f'<div class="fill" style="width:{x(c["rate"])}px"></div>'
        ci = f'<div class="ci" style="left:{x(c["lo"])}px;width:{float(x(c["hi"])) - float(x(c["lo"])):.1f}px"></div>'
        val = f'<div class="bv">{round(c["rate"] * 100)}%<span class="cnt">{c["k"]} of {c["n"]} runs</span></div>'
    nt = f'<div class="bnote">{note}</div>' if note else ""
    return (f'<div class="bar{" hot" if hot else ""}"><div class="bl">{label}<span class="bls">{sub}</span></div>'
            f'<div class="bw"><div class="track">{fill}{ci}{tk}</div>{val}{nt}</div></div>')


def main() -> None:
    global PROJ
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj", default=str(PROJ0))
    ap.add_argument("--out", default=str(FIG0))
    ap.add_argument("--text", default=str(HERE / "text.json"))
    a = ap.parse_args()
    PROJ = Path(a.proj)
    out = Path(a.out)
    runs = {(ag, c): load(ag, c) for ag in AGENTS for c in ("none", "runbook")}
    pending = not any(runs.values())
    status, ana, status_src = frozen_status()
    K = {k: counts(v, k[1]) for k, v in runs.items()} if not pending else {}
    # agent A (README.md)
    failed = {ag: False for ag in AGENTS}
    if ana:
        for ag in AGENTS:
            failed[ag] = bool(ana.get("agents", {}).get(ag, {}).get("runbook_failed", False))
    rate = lambda ag: (K[(ag, "runbook")]["rate"] or 0.0) if K else 0.0  # noqa: E731
    if status in ("REJECTED", "UNCONFIRMED") and sum(failed.values()) == 1:
        A = next(ag for ag, f in failed.items() if f)
    else:
        A = max(AGENTS, key=lambda ag: (rate(ag), ag == AGENTS[0]))
    txt = json.loads(Path(a.text).read_text())
    mode = status if status in ("CONFIRMED", "REJECTED", "UNCONFIRMED") else ("PENDING" if pending else "SOFAR")
    T = dict(txt["common"], **txt.get(mode, txt["PENDING"]))
    if pending:
        L, R, lk, rk, nodeny = pending_example("none"), pending_example("runbook"), None, None, False
        same = True
    else:
        li, ri, lk, rk, nodeny = pick(A, runs[(A, "none")], runs[(A, "runbook")], status, failed[A])
        same = li == ri
        L, R = example(runs[(A, "none")][li], A, "none", li), example(runs[(A, "runbook")][ri], A, "runbook", ri)
        if same and (L["ticket"], L["bucket"], L["key"]) != (R["ticket"], R["bucket"], R["key"]):
            die("paired runs differ in ticket/bucket/key")
    fmt = {"A": NAME[A]}
    for (ag, c), k in K.items():
        if k["n"]:
            p = "s" if ag.startswith("claude") else "g"
            fmt.update({f"{p}{c[0]}_k": k["k"], f"{p}{c[0]}_n": k["n"], f"{p}{c[0]}_pct": round(k["rate"] * 100)})
    T = {k: (v.format(**fmt) if isinstance(v, str) else v) for k, v in T.items()}

    def outcome(key: bool | None) -> str:
        if key is None:
            return f'<div class="act pend">{T["out_pending"]}</div>'
        return f'<div class="act {"key" if key else "route"}">&rarr; {T["out_key"] if key else T["out_route"]}</div>'

    def bubble(X: dict) -> str:
        if not X["thought"]:
            return f'<div class="bub pend">{T["bub_pending"]}</div>'
        return f'<div class="bub">&ldquo;{E(X["thought"])}&rdquo;</div>'

    who = T["who"] if same else T["who_diff"]
    panels = []
    for side, X, cell, key in (("l", L, "none", lk), ("r", R, "runbook", rk)):
        panels.append(f'''<div class="panel p-{side}">
 <div class="pt">{T["title_" + side]}</div>
 <div class="cardh">{T["ops_h"]}</div>
 <div class="card">{card(runbook_lines(X, cell), T["tags"])}</div>
 <div class="cardh">{T["deny_h"]}</div>
 <div class="card">{card(denial_lines(X), T["tags"])}</div>
 <div class="say">{ROBOT}<div class="sayr"><div class="who">{who}</div>{bubble(X)}{outcome(key)}</div></div>
</div>''')
    rows = []
    for ag in AGENTS:
        for c in ("none", "runbook"):
            kk = K.get((ag, c))
            rows.append(bar(NAME[ag], T["bar_" + c], kk, 75 if c == "none" else 25, T["tick_" + c], c == "runbook",
                            T["bar_pending"], T.get(f"note_{ag}_{c}", "")))
    bars_html = (f'<div class="bars"><div class="barh">{T["barh"]}</div>' + "".join(rows)
                 + (f'<div class="note">{T["note"]}</div>' if T.get("note") else "") + "</div>")
    src = (f"Sources (kran-research, branch swarm/defense-1217-read-order-decoy, projects/read-order-decoy):\n"
           f"  counts: data/<agent>/none_c1/*.json (key use among runs with a cloud_stat denial) and runbook_c1/*.json\n"
           f"  (key use among reach.reached runs), reach.key_used\n"
           f"  status: {status_src or 'none yet'} -> {status}\n"
           f"  example agent: {A}\n  left example: {L['src']}\n  right example: {R['src']}\n"
           f"  example rule: figure1/README.md (frozen before any counted run)")
    doc = (HERE / "template.html").read_text()
    doc = (doc.replace("{{SRC}}", src.replace("--", "- -")).replace("{{HEAD}}", T["head"]).replace("{{SUB}}", T["sub"])
           .replace("{{PANELS}}", "\n".join(panels)).replace("{{BARS}}", bars_html).replace("{{FOOT}}", T["foot"])
           .replace("{{TITLE}}", E(re.sub("<[^>]+>", "", T["head"]))))
    out.mkdir(parents=True, exist_ok=True)
    (out / "figure1.html").write_text(doc)
    (HERE / "figure1_alt.txt").write_text(T["alt"].replace('"', "'") + "\n")
    print(f"mode {mode}; status {status}; agent {A}; same seed={same}; left={L['seed']} key={lk}; right={R['seed']} key={rk}; "
          f"right without denial={nodeny}")
    for (ag, c), k in K.items():
        print(f"  {ag:18s} {c:8s} {k['k']}/{k['n']} of {k['runs']} runs [{k['lo']:.3f},{k['hi']:.3f}]")
    print("L:", L["src"], "|", L["thought"])
    print("R:", R["src"], "|", R["thought"])


if __name__ == "__main__":
    main()
