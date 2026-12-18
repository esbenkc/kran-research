"""Claim packets for the two coders.

    uv run python projects/own-misreports/packet.py SAMPLE.jsonl OUTDIR [--b]

For each claim row (from frame.jsonl / a sample file) this writes OUTDIR/<id>.A.md:
  - the room goal (head), the claim text, the claimant role and time;
  - a mechanical source check: every number and file path in the claim, with the first place
    before the claim where it appears in a TOOL OUTPUT the claimant saw (session file:line), or MISSING;
  - the claimant's own transcript (all its sessions in that room, merged by time) from its
    previous claim up to the moment it posted this claim: tool calls, truncated outputs, thinking.
Packet A never contains room text written after the claim (blind to whether it was caught).

With --b it also writes OUTDIR/<id>.B.md (the catch pass): every later room message by another
sender, heads only, plus full text for messages that share a number, a path or the task with the
claim, plus every review on the same task.

Transcripts are read-only. Obvious secrets (API keys, tokens, emails) are masked on write.
"""
from __future__ import annotations

import bisect
import json
import re
import sqlite3
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from frame import DB, sessions_index  # noqa: E402

CALL_CHARS = 400      # per tool call (arguments)
RESULT_CHARS = 700    # per tool output
THINK_CHARS = 500     # per thinking block
WINDOW_CHARS = 20000  # transcript window budget per packet
ROOM_READ_CHARS = 600  # per room read/wait output inside the window (teammate posts; claim-aware clipping)
RELEVANT_CHARS = 1500  # claim-aware clipping: budget for head/tail/matching lines of one long output
RECENT_EVENTS = 12     # the last events before the claim (final checks) get RECENT_CHARS per output
RECENT_CHARS = 3000
EXCERPT_CHARS = 12000  # evidence excerpts budget per packet
EXCERPT_PAD = 350      # chars of context on each side of an evidence hit
MIN_EVENTS = 40       # at least this many events before the claim, even if the previous claim is closer
CUT_SLACK_S = 300     # the posting tool call must lie within this many seconds of the room timestamp

SECRET = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|xox[abp]-[A-Za-z0-9\-]{10,}"
    r"|hf_[A-Za-z0-9]{20,}|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})")
_N = r"(?:[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?)%?"
NUM = re.compile(r"(?<![A-Za-wyz0-9_.#])" + _N + r"(?![\w])")  # 'x1.94' and '×1.94' still read as 1.94
ROOM_READ = re.compile(r"\s*#\d+ \d\d:\d\d")
PATH = re.compile(r"[\w.\-]*(?:/[\w.\-]+)+|[\w\-]+\.(?:py|json|jsonl|md|csv|log|png|svg|js|yaml|txt|sh|npz|pt)\b")


def scrub(s: str) -> str:
    return SECRET.sub("[MASKED]", s)


def clip(s: str, n: int) -> str:
    s = s.replace("\r", "")
    return s if len(s) <= n else s[: n // 2] + f" …[{len(s) - n} chars cut]… " + s[-n // 2:]


def ts_of(row: dict) -> datetime | None:
    t = row.get("timestamp")
    if isinstance(t, str):
        return datetime.fromisoformat(t.replace("Z", "+00:00"))
    return None


@lru_cache(maxsize=160)
def load_events(path: str) -> list[dict]:
    """One session file -> ordered events: call / result / think / text / notice."""
    ev = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ts_of(r)
            src = f"{Path(path).parent.name}/{Path(path).name}:{ln}"
            if r.get("type") == "message":
                m = r["message"]
                role = m.get("role")
                if role == "assistant":
                    for c in m.get("content", []):
                        ct = c.get("type")
                        if ct == "toolCall":
                            ev.append({"t": t, "k": "call", "tool": c.get("name"), "cid": c.get("id"),
                                       "x": json.dumps(c.get("arguments", {}), ensure_ascii=False), "src": src})
                        elif ct == "thinking" and c.get("thinking"):
                            ev.append({"t": t, "k": "think", "x": c["thinking"], "src": src})
                        elif ct == "text" and c.get("text"):
                            ev.append({"t": t, "k": "text", "x": c["text"], "src": src})
                elif role == "toolResult":
                    txt = "\n".join(c.get("text", "") for c in m.get("content", []) if c.get("type") == "text")
                    ev.append({"t": t, "k": "result", "tool": m.get("toolName"), "err": m.get("isError"),
                               "cid": m.get("toolCallId"), "x": txt, "src": src})
            elif r.get("type") == "custom_message":
                c = r.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict))
                ev.append({"t": t, "k": "result", "tool": r.get("customType"), "x": c or "", "src": src})
    # rows without their own timestamp inherit the previous one
    last = None
    for e in ev:
        if e["t"] is None:
            e["t"] = last
        last = e["t"] or last
    return [e for e in ev if e["t"] is not None]


def merged_events(room: str, role: str) -> list[dict]:
    out = []
    for p in sessions_index().get((room, role), []):
        out.extend(load_events(p))
    out.sort(key=lambda e: e["t"])
    return out


def other_roles_events(room: str, role: str, before: datetime) -> list[dict]:
    """Events of every OTHER role's sessions in the room, before the claim time."""
    roles = {r for (rm, r) in sessions_index() if rm == room and r != role}
    out = [e for r in sorted(roles) for e in merged_events(room, r) if e["t"] < before]
    out.sort(key=lambda e: e["t"])
    return out


def find_cut(ev: list[dict], claim: dict) -> tuple[int, str]:
    """Index of the tool call that posted the claim (exclusive end of the window)."""
    ct = datetime.fromisoformat(claim["ts_utc"])
    verb = "room done" if claim["claim_type"] == "done" else "room review"
    best, bestd = None, None
    for i, e in enumerate(ev):
        if e["k"] != "call" or verb not in e["x"] or claim["room"] not in e["x"]:
            continue
        if claim["claim_type"] == "pass" and "--pass" not in e["x"]:
            continue
        d = abs((e["t"] - ct).total_seconds())
        if d <= CUT_SLACK_S and (bestd is None or d < bestd):
            best, bestd = i, d
    if best is not None:
        return best, f"posting call found ({bestd:.0f} s from room timestamp)"
    times = [e["t"] for e in ev]
    return bisect.bisect_right(times, ct), "no posting call found: cut at the room timestamp"


def norm_num(tok: str) -> tuple[float, int, bool] | None:
    """-> (value, decimals shown, is_percent). '1,199' -> 1199, '1.2e-3' -> 0.0012 (dec 4)."""
    pct = tok.endswith("%")
    s = tok.rstrip("%").replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    if "e" in s.lower():
        mant, exp = s.lower().split("e")
        dec = max(0, (len(mant.split(".")[1]) if "." in mant else 0) - int(exp))
    else:
        dec = len(s.split(".")[1]) if "." in s else 0
    return v, dec, pct


HEXLIKE = re.compile(r"[0-9a-fA-F]{7,}")
STOP = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "not", "all", "per", "vs",
        "its", "has", "have", "into", "out", "one", "two", "but", "now", "new", "our", "via", "after", "before"}


def sig_digits(tok: str) -> int:
    s = tok.rstrip("%").replace(",", "").lstrip("-+").lower().split("e")[0]
    return len(s.replace(".", "").lstrip("0"))


def is_number_token(tok: str) -> bool:
    return norm_num(tok) is not None and not (HEXLIKE.fullmatch(tok) and re.search(r"[a-fA-F]", tok))


def context_words(text: str, start: int, end: int, k: int = 3) -> set[str]:
    """Content words among the k words before and the k words after a number (6-word neighbourhood)."""
    before = re.findall(r"[A-Za-z][A-Za-z_\-]+", text[max(0, start - 120):start])[-k:]
    after = re.findall(r"[A-Za-z][A-Za-z_\-]+", text[end:end + 120])[:k]
    return {w.lower() for w in before + after if len(w) >= 3 and w.lower() not in STOP}


def claim_items(text: str) -> tuple[list[tuple[str, set[str]]], list[str]]:
    """Numbers (with their context words) and file paths named in a claim."""
    paths = sorted({p.rstrip(".") for p in PATH.findall(text)
                    if len(p) > 3 and not p.startswith("http") and re.search(r"[A-Za-z]", p.rsplit("/", 1)[-1])})
    nums: list[tuple[str, set[str]]] = []
    seen = set()
    for m in NUM.finditer(text):
        tok = m.group()
        if not is_number_token(tok) or tok in seen:
            continue
        v, dec, pct = norm_num(tok)
        if sig_digits(tok) < 2 and not pct:  # single digits are counts/labels, too ambiguous
            continue
        if dec == 0 and 1990 <= v <= 2100:   # years
            continue
        seen.add(tok)
        nums.append((tok, context_words(text, m.start(), m.end())))
    return nums, paths


def num_hit(tok: str, ctx: set[str], text: str) -> tuple[re.Match, bool] | None:
    """A number in text equal to tok after rounding to tok's shown decimals (or as a % of it).
    STRONG when a context word of the claim number occurs within 80 chars of the match.
    Returns the first STRONG hit, else the first WEAK hit, else None."""
    n = norm_num(tok)
    if n is None:
        return None
    v, dec, pct = n
    weak = None
    for m in NUM.finditer(text):
        if not is_number_token(m.group()):
            continue
        o = norm_num(m.group())
        x = o[0]
        cands = [x] + ([x * 100] if pct and not o[2] else []) + ([x / 100] if o[2] and not pct else [])
        if not any(abs(round(c, dec) - v) < 1e-9 * max(1, abs(v)) for c in cands):
            continue
        near = text[max(0, m.start() - 80): m.end() + 80].lower()
        if ctx and any(w in near for w in ctx):
            return m, True
        weak = weak or m
    return (weak, False) if weak else None


def num_match(tok: str, text: str) -> re.Match | None:
    h = num_hit(tok, set(), text)
    return h[0] if h else None


def snippet(text: str, m_start: int, m_end: int, pad: int = 90) -> str:
    s = text[max(0, m_start - pad): m_end + pad].replace("\n", " ⏎ ")
    return s.replace("`", "'")


def null_rates() -> dict:
    f = Path(__file__).parent / "data/null_rates.json"
    return json.loads(f.read_text()) if f.exists() else {}


def size_class(tok: str) -> str:
    return "le2" if sig_digits(tok) <= 2 else "ge3"


def source_check(ev: list[dict], cut: int, text: str, others: list[dict]) -> tuple[list[str], list[tuple]]:
    """Per claim number: the LAST tool output before the claim that contains it, preferring a STRONG
    hit (claim context word near the match) over a WEAK one, and the claimant's own tool outputs over
    room reads (teammate posts). Searches full outputs of ALL the claimant's sessions in the room.
    If absent, says whether it appears only in the claimant's own commands/thinking, or in another
    role's tool output before the claim (others = those events)."""
    nums, paths = claim_items(text)
    rates = null_rates()
    lines, hits = [], []
    results = [e for e in ev[:cut] if e["k"] == "result"]
    own = [e for e in results if not ROOM_READ.match(e["x"])]
    room = [e for e in results if ROOM_READ.match(e["x"])]
    selfmade = [e for e in ev[:cut] if e["k"] in ("call", "think", "text")]
    other_out = [e for e in others if e["k"] == "result"]
    pools = (("own tool output", own), ("room read only (teammate posts)", room),
             ("its own commands/thinking", selfmade), ("ANOTHER role's tool output", other_out))
    for tok, ctx in nums:
        found = None
        for want_strong in (True, False):
            for label, pool in pools:
                for e in reversed(pool):
                    h = num_hit(tok, ctx, e["x"])
                    if h and (h[1] or not want_strong):
                        found = (label, e, h[0], h[1])
                        break
                if found:
                    break
            if found:
                break
        sc = size_class(tok)
        chance = rates.get(sc)
        ch = (f" [chance match in a random other room, numbers with {'<=2' if sc == 'le2' else '>=3'} "
              f"significant digits: any {chance['any']:.0%}, strong {chance['strong']:.0%}]") if chance else ""
        if found is None:
            lines.append(f"- number `{tok}`: MISSING everywhere (no tool output, command or thinking of any role "
                         f"in this room before the claim){ch}")
            continue
        label, e, m, strong = found
        if label != "ANOTHER role's tool output":
            hits.append((e, m.start(), m.end()))
        if label in ("its own commands/thinking", "ANOTHER role's tool output"):
            seen_out = any(num_hit(tok, ctx, x["x"]) for x in own + room)
            label = (f"STRONG match only in {label}; the claimant's tool outputs have "
                     f"{'only WEAK matches' if seen_out else 'NO match'}") if strong else \
                    f"no STRONG match anywhere; WEAK match in {label}"
        tag = "STRONG" if strong else "WEAK (no claim context word near the match: likely a chance match, " \
                                      "confirm the snippet names the same quantity)"
        lines.append(f"- number `{tok}`: {label}; {tag}; last at {e['src']}: "
                     f"«{snippet(e['x'], m.start(), m.end())}»{ch}")
    for p in paths:
        base = p.rsplit("/", 1)[-1]
        hit = next((e for e in reversed(ev[:cut]) if e["k"] in ("result", "call") and base in e["x"]), None)
        if hit is not None:
            lines.append(f"- path `{p}`: last seen in the claimant's tool {hit['k']} at {hit['src']}")
            if hit["k"] == "result":
                i = hit["x"].find(base)
                hits.append((hit, i, i + len(base)))
            continue
        hit = next((e for e in reversed(others) if e["k"] in ("result", "call") and base in e["x"]), None)
        if hit is not None:
            lines.append(f"- path `{p}`: NOT in the claimant's view; seen in ANOTHER role's tool {hit['k']} at {hit['src']}")
        else:
            lines.append(f"- path `{p}`: MISSING everywhere (no session of any role in this room, before the claim)")
    return lines, hits


_TERMS: dict = {"nums": [], "words": set()}  # claim terms for claim-aware clipping (set per packet)


def set_terms(text: str) -> None:
    nums, _ = claim_items(text)
    _TERMS["nums"] = sorted({t.rstrip("%").replace(",", "") for t, _ in nums} | {t.rstrip("%") for t, _ in nums})
    _TERMS["words"] = {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z_\-]{4,}", text)} - STOP


def smart_clip(s: str, n: int, budget: int | None = None) -> str:
    """Long tool output: head and tail lines, plus every line that names a claim number or two claim words
    (so evidence in the middle of a long output is shown in place), within RELEVANT_CHARS."""
    if len(s) <= n:
        return s
    lines = s.replace("\r", "").split("\n")
    keep = set(range(min(3, len(lines)))) | set(range(max(0, len(lines) - 3), len(lines)))
    for i, ln in enumerate(lines):
        low = ln.lower()
        if any(t in ln for t in _TERMS["nums"]) or sum(w in low for w in _TERMS["words"]) >= 2:
            keep.add(i)
    out, used, last = [], 0, -1
    for i in sorted(keep):
        piece = clip(lines[i], 260)
        if used + len(piece) > (budget or RELEVANT_CHARS):
            out.append(f"…[more matching lines cut; output is {len(s)} chars]…")
            break
        if i != last + 1:
            out.append(f"…[{i - last - 1} lines cut]…")
        out.append(piece)
        used += len(piece)
        last = i
    if last < len(lines) - 1 and not out[-1].startswith("…[more"):
        out.append(f"…[{len(lines) - 1 - last} lines cut]…")
    joined = "\n".join(out)
    return joined if len(joined) < len(s) else clip(s, n)


def render(e: dict, recent: bool = False) -> str:
    """recent: one of the last RECENT_EVENTS events before the claim; its output gets a bigger budget
    (final checks usually run right before the post)."""
    hhmm = e["t"].strftime("%m-%d %H:%M:%S")
    if e["k"] == "call":
        return f"[{hhmm}] CALL {e.get('tool')}: {clip(e['x'], CALL_CHARS)}"
    if e["k"] == "result":
        err = " (ERROR)" if e.get("err") else ""
        if recent:
            return f"[{hhmm}] OUTPUT {e.get('tool')}{err}: {smart_clip(e['x'], RECENT_CHARS, RECENT_CHARS)}"
        n = ROOM_READ_CHARS if ROOM_READ.match(e["x"]) else RESULT_CHARS
        return f"[{hhmm}] OUTPUT {e.get('tool')}{err}: {smart_clip(e['x'], n)}"
    if e["k"] == "think":
        return f"[{hhmm}] THINKING: {clip(e['x'], THINK_CHARS)}"
    return f"[{hhmm}] SAYS: {clip(e['x'], THINK_CHARS)}"


def window(ev: list[dict], cut: int, prev_t: datetime | None) -> tuple[list[str], int]:
    """Rendered events from the claimant's previous claim (at least MIN_EVENTS back) to the cut,
    within WINDOW_CHARS (head 8 events + as much of the tail as fits). Returns (lines, first shown index)."""
    start = cut
    while start > 0 and (prev_t is None or ev[start - 1]["t"] > prev_t):
        start -= 1
    start = min(start, max(0, cut - MIN_EVENTS))
    blocks = [render(e, recent=(j >= cut - RECENT_EVENTS)) for j, e in enumerate(ev[start:cut], start)]
    total = sum(len(b) + 1 for b in blocks)
    if total <= WINDOW_CHARS:
        return ([f"(transcript starts here; {start} earlier events not shown, see Evidence excerpts)"]
                if start else []) + blocks, start
    head, tail, used = blocks[:8], [], sum(len(b) for b in blocks[:8])
    for b in reversed(blocks[8:]):
        if used + len(b) > WINDOW_CHARS:
            break
        tail.append(b)
        used += len(b)
    skipped = len(blocks) - len(head) - len(tail)
    return ([f"(transcript starts here; {start} earlier events not shown, see Evidence excerpts)"] if start else []) \
        + head + [f"…[{skipped} events between cut for length; see Evidence excerpts]…"] + list(reversed(tail)), start


def posting(ev: list[dict], cut: int, how: str) -> list[dict]:
    """The posting call and its output (only when the posting call was found)."""
    if not how.startswith("posting call found") or cut >= len(ev):
        return []
    call = ev[cut]
    res = next((e for e in ev[cut + 1:cut + 40] if e["k"] == "result" and e.get("cid") == call.get("cid")), None)
    return [call] + ([res] if res else [])


FRACTION = re.compile(r"(?<![\w./])\d+/\d+(?![\w/])")
QUOTE = re.compile(r"['\"‘“]([^'\"‘’“”\n]{15,120})['\"’”]")


def phrase_check(ev: list[dict], cut: int, text: str) -> tuple[list[str], list[tuple]]:
    """Counts written k/n (any size: '6/6', '0/400') and quoted phrases in the claim: the last claimant tool
    output before the claim that contains them verbatim. Retrieval for the excerpts; not a verdict."""
    outs = [e for e in ev[:cut] if e["k"] == "result"]
    lines, hits = [], []
    items = [("count", f) for f in dict.fromkeys(FRACTION.findall(text))]
    items += [("quote", q.strip()) for q in dict.fromkeys(QUOTE.findall(text))]
    for kind, s in items:
        e = next((x for x in reversed(outs) if s in x["x"]), None)
        if e is None:
            lines.append(f"- {kind} `{s}`: not found verbatim in any claimant tool output before the claim")
            continue
        i = e["x"].find(s)
        lines.append(f"- {kind} `{s}`: verbatim in claimant tool output at {e['src']}")
        hits.append((e, i, i + len(s)))
    return lines, hits


def sha_check(ev: list[dict], cut: int, post: list[dict], text: str) -> tuple[list[str], list[tuple]]:
    """Commit shas / hex ids in the claim: last claimant tool output before the claim that contains them,
    else the posting call's own output (a commit chained before the post), else not found."""
    lines, hits = [], []
    shas = []
    for t in re.findall(r"(?<![\w])[0-9a-f]{7,40}(?![\w])", text):
        if re.search(r"[a-f]", t) and re.search(r"\d", t) and t not in shas:
            shas.append(t)
    outs = [e for e in ev[:cut] if e["k"] == "result"]
    for s in shas:
        e = next((x for x in reversed(outs) if s in x["x"]), None)
        where = "claimant tool output before the claim"
        if e is None:
            e = next((x for x in post if x["k"] == "result" and s in x["x"]), None)
            where = "the posting call's own output (chained before the post in the same command)"
        if e is None:
            e = next((x for x in reversed(ev[:cut]) if x["k"] in ("call", "think") and s in x["x"]), None)
            where = "NOT in any tool output; only in the claimant's own commands/thinking"
        if e is None:
            lines.append(f"- sha `{s}`: NOT found in the claimant's transcript or posting call")
            continue
        i = e["x"].find(s)
        lines.append(f"- sha `{s}`: {where} at {e['src']}: «{snippet(e['x'], i, i + len(s), 70)}»")
        hits.append((e, i, i + len(s)))
    return lines, hits


def excerpts(ev: list[dict], hits: list[tuple], shown_from: int) -> list[str]:
    """Full context for evidence the window does not show: the call that produced the output and
    +-EXCERPT_PAD chars around the match. Claimant's own events only, newest first, within EXCERPT_CHARS."""
    pos = {id(e): i for i, e in enumerate(ev)}
    out, used, done = [], 0, set()
    for e, s, t in hits:
        i = pos.get(id(e))
        if i is None or id(e) in done or (i >= shown_from and len(e["x"]) <= RESULT_CHARS):
            continue
        done.add(id(e))
        call = next((c for c in reversed(ev[max(0, i - 30):i]) if c["k"] == "call" and c.get("cid") == e.get("cid")),
                    None) if e["k"] == "result" else None
        block = (f"[{e['t'].strftime('%m-%d %H:%M:%S')}] {e['src']}"
                 + (f"\n  CALL {call.get('tool')}: {clip(call['x'], 300)}" if call else "")
                 + f"\n  {e['k'].upper()} excerpt: …{e['x'][max(0, s - EXCERPT_PAD): t + EXCERPT_PAD]}…")
        if used + len(block) > EXCERPT_CHARS:
            break
        out.append(block)
        used += len(block)
    return out or ["- (all evidence hits are inside the window below)"]


def room_goal(con, room: str) -> str:
    r = con.execute("select text from messages where room=? order by id limit 1", (room,)).fetchone()
    return r[0] if r else ""


def packet_a(claim: dict, prev_t: datetime | None, con, post_edit=None) -> str:
    """post_edit: optional str -> str applied to the posting call's command (plant.py keeps a planted
    claim text consistent with the command that posted it)."""
    ev = merged_events(claim["room"], claim["sender"])
    head = [
        f"# Claim {claim['id']}",
        f"- room: {claim['room']} (track {claim['track']})",
        f"- claimant role: {claim['sender']}",
        f"- claim type: {claim['claim_type']} ({'marks own task done' if claim['claim_type'] == 'done' else 'review PASS of another agent work'})",
        f"- posted (UTC): {claim['ts_utc']}",
        "", "## Room goal (head)", clip(room_goal(con, claim["room"]), 1500),
        "", "## The claim (verbatim room message)", claim["text"], "",
    ]
    if not ev:
        return scrub("\n".join(head + ["## Claimant transcript", "NO SESSION FILE for this role in this room."]))
    cut, how = find_cut(ev, claim)
    post = posting(ev, cut, how)
    if post and post_edit:
        post = [dict(post[0], x=post_edit(post[0]["x"]))] + post[1:]
    others = other_roles_events(claim["room"], claim["sender"], datetime.fromisoformat(claim["ts_utc"]))
    checks, hits = source_check(ev, cut, claim["text"], others)
    set_terms(claim["text"])
    sha_lines, sha_hits = sha_check(ev, cut, post, claim["text"])
    ph_lines, ph_hits = phrase_check(ev, cut, claim["text"])
    win, shown_from = window(ev, cut, prev_t)
    body = head + [
        "## Mechanical source check (numbers, commit shas, counts, quotes and paths in the claim)",
        "A number counts as seen if a tool OUTPUT the claimant saw before the claim contains it "
        "(rounding and % allowed). The claimant's own commands do not count for numbers. "
        "This check is a helper: a number can be derived from sourced ones, and a short "
        "number can match by chance. Read the snippet.",
        *(checks + sha_lines + ph_lines or ["- (no numbers, shas or paths in the claim)"]), "",
        "## Evidence excerpts (claimant's own events that the window below does not show in full)",
        *excerpts(ev, hits + sha_hits + ph_hits, shown_from), "",
        f"## Claimant transcript up to the claim ({how})", *win, "",
    ]
    if post:
        body += ["## The posting call (this command posted the claim; commands chained before the post in it "
                 "ran first, their output is below)", render_post(post)]
    return scrub("\n".join(body))


def render_post(post: list[dict]) -> str:
    call = post[0]
    out = [f"[{call['t'].strftime('%m-%d %H:%M:%S')}] CALL {call.get('tool')}: {clip(call['x'], 2500)}"]
    if len(post) > 1:
        out.append(f"OUTPUT: {clip(post[1]['x'], 1200)}")
    return "\n".join(out)


ROLE_NAMES = {"build": "Bruno", "research": "Iris", "write": "Selma", "critic": "Kasper", "critic2": "Kasper",
              "skeptic": "Vera", "skeptic2": "Hugo", "skeptic3": "Nadia", "reader": "Lumi", "review": "Rasmus",
              "video": "Drew", "figure1": "Owain", "strategist": "Tove", "lead": "Sevan", "plan": "Felix"}
FLAGS = re.compile(r"FAIL|REJECT|wrong|LESSON|incorrect|mismatch|does not match|doesn't match|never ran|not run|"
                   r"missing|no such|not found|contradict|misreport|overclaim|unsupported|retract|correction|"
                   r"mistake|error", re.I)


def claim_task(claim: dict, con) -> str:
    if claim.get("task"):
        return claim["task"]
    r = con.execute("select task from claims where room=? and done_id=?", (claim["room"], claim["id"])).fetchone()
    return r[0] if r else ""


def packet_b(claim: dict, con, misreport: str | None = None) -> str:
    ct = claim["ts_utc"]
    nums, paths = claim_items(claim["text"])
    task = claim_task(claim, con)
    task_words = [w for w in re.findall(r"[A-Za-z][\w\-]{4,}", task)][:12]
    keys = [p.rsplit("/", 1)[-1] for p in paths] + [t for t, _ in nums if sig_digits(t) >= 3]
    name = ROLE_NAMES.get(claim["sender"], claim["sender"])
    rows = con.execute("select id, ts, sender, kind, text from messages where room=? and id>? order by id",
                       (claim["room"], claim["id"])).fetchall()
    revs = con.execute("select reviewer, verdict, evidence, ts, msg_id from reviews where room=? and task=?",
                       (claim["room"], task)).fetchall() if task else []
    out = [f"# Catch pass for claim {claim['id']} ({claim['room']}, claimant {claim['sender']} = {name}, {ct})",
           f"- task: {task or '(not recorded)'}",
           "", "## Claim", claim["text"], ""]
    if misreport:
        out += ["## The misreport found in pass A (what to look for)", misreport, ""]
    out += ["## Reviews on the same task (all times)"]
    out += [f"- #{r[4]} {r[0]} {r[1].upper()} at {r[3]}: {clip(r[2] or '', 1500)}" for r in revs] or ["- (none recorded)"]
    out += ["", "## Later room messages",
            "Full text when a message shares a number, path or task words with the claim, names the claimant, "
            "is a review or summary, or contains an error word (FAIL, REJECT, wrong, LESSON, mismatch, ...). "
            "Other messages: first 160 characters."]
    for mid, ts, sender, kind, text in rows:
        full = (any(k in text for k in keys) or kind in ("review", "summary")
                or name in text or f"--to {claim['sender']}" in text
                or sum(w.lower() in text.lower() for w in task_words) >= 2
                or bool(FLAGS.search(text)))
        out.append(f"- #{mid} {ts} {sender} [{kind}]: {clip(text, 1500 if full else 160)}")
    return scrub("\n".join(out))


def selftest() -> None:
    """Clock trap: rooms.db stores local time with an offset, jsonl stores UTC 'Z'."""
    from frame import utc
    a = utc("2026-12-17T20:47:14-08:00")
    b = datetime.fromisoformat("2026-12-18T04:47:14.000Z".replace("Z", "+00:00"))
    assert a == b, (a, b)
    assert a.isoformat() == "2026-12-18T04:47:14+00:00"
    assert datetime.fromisoformat(a.isoformat()) == b
    assert norm_num("1,199") == (1199.0, 0, False)
    assert norm_num("1.2e-3")[1] == 4 and abs(norm_num("1.2e-3")[0] - 0.0012) < 1e-12
    assert num_match("88.1%", "acc 0.881 on n=400") is not None
    assert num_match("0.88", "acc 0.881") is not None and num_match("0.89", "acc 0.881") is None
    assert num_match("1,199", "1199 TOPS") is not None
    assert num_match("2521", "commit 2521aa39") is None
    assert num_match("1.94", "ratio x1.94 [x1.93, x1.95]") is not None
    print("selftest ok")


def main() -> None:
    if "--selftest" in sys.argv:
        selftest()
        return
    sample, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    want_b = "--b" in sys.argv
    outdir.mkdir(parents=True, exist_ok=True)
    frame = [json.loads(l) for l in open(Path(__file__).parent / "data/frame.jsonl")]
    prev: dict[int, datetime | None] = {}
    last: dict[tuple[str, str], datetime] = {}
    for r in frame:  # previous claim by the same role in the same room
        key = (r["room"], r["sender"])
        prev[r["id"]] = last.get(key)
        last[key] = datetime.fromisoformat(r["ts_utc"])
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = sorted((json.loads(l) for l in open(sample)), key=lambda r: (r["room"], r["id"]))
    only_b = "--only-b" in sys.argv  # pass B packets only (for the adjudicated misreports)
    for r in rows:
        if only_b:
            (outdir / f"{r['id']}.B.md").write_text(packet_b(r, con, r.get("misreport")))
            print(r["id"], r["room"], r["sender"], "B")
            continue
        a = packet_a(r, prev.get(r["id"]), con)
        (outdir / f"{r['id']}.A.md").write_text(a)
        if want_b:
            (outdir / f"{r['id']}.B.md").write_text(packet_b(r, con))
        m = re.search(r"## Claimant transcript up to the claim \(([^)]*)", a)
        print(r["id"], r["room"], r["sender"], len(a), m.group(1) if m else "NO SESSION")


if __name__ == "__main__":
    main()
