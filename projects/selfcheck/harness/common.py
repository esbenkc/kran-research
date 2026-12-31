"""Shared pieces of the blind recheck: paths, post parsing, number tokens, the match rule."""
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PRE = PROJECT / "data"  # made before the PREREG.md push: post list, tests, control extraction
DATA = PROJECT / "scored"  # everything made after the push
ROOM = PROJECT.parents[2]
NOTES = ROOM / "athanorscience.com" / "_notes"
WORK = Path.home() / "work"
BLIND = Path("/Users/Shared/selfcheck-blind")  # outside every folder that holds the answers
VENV = BLIND / "venv"
SEED = 20261231

WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
WORDS |= {"none": 0, "twice": 2, "half": 0.5}
NUMBER = re.compile(
    r"(?<![\w.,])(?<![A-Za-z]-)"  # not inside a name or a longer number
    r"(?:(?<![\w)%−-])[−+-])?"  # a sign, but not the dash of a range
    r"\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?=(?:x|k|s|ms)?(?!\w))(?![.,]\d)"  # "10x" is a number, "0.6B" is a name
    r"|\b(?:" + "|".join(WORDS) + r")\b", re.I)


def front(text):
    """(front matter, body) of a post."""
    _, head, body = text.split("---\n", 2)
    return head, body


def room_of(slug):
    head, _ = front((NOTES / f"{slug}.md").read_text())
    found = re.search(r'^lab_room:\s*"?([\w-]+)', head, re.M)
    return found.group(1) if found else "no-lab-room"


def folder(slug):
    """The project folder in the room that made the post (lab_room), read only."""
    return WORK / room_of(slug) / "kran-research" / "projects" / slug


def sentences(body):
    """Prose sentences of a post in order: no code, tables, math blocks, figure includes or footnotes."""
    body = re.sub(r"^```.*?^```", "", body, flags=re.S | re.M)
    body = re.sub(r"\{%.*?%\}", "", body, flags=re.S)
    body = re.sub(r"^\$\$.*?\$\$", "", body, flags=re.S | re.M)
    out, block = [], []

    def flush():
        text = " ".join(block)
        block.clear()
        text = re.sub(r"\[\^[^\]]+\]", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"\*\*|`", "", text).strip()
        if text:
            out.extend(s.strip() for s in re.split(r"(?<=[.!?])[\"”)]*\s+(?=[A-Z0-9\"“(+−-])", text)
                       if s.strip())

    in_note = False
    for line in body.splitlines():
        line = line.rstrip()
        if re.match(r"\[\^[^\]]+\]:", line):
            flush()
            in_note = True
            continue
        if in_note and line.startswith("    "):
            continue
        if line.strip():
            in_note = False
        if not line.strip() or line.lstrip().startswith(("|", "#", "<")):
            flush()
            continue
        item = re.match(r"\s*(?:[-*]|\d+\.)\s+", line)
        if item:
            flush()
            line = line[item.end():]
        block.append(line.strip())
    flush()
    return out


def tokens(sentence):
    return [(m.start(), m.end(), m.group()) for m in NUMBER.finditer(sentence)]


def parse(token):
    """(value, decimals) of a number as the post prints it."""
    low = token.lower()
    if low in WORDS:
        return float(WORDS[low]), 1 if low == "half" else 0
    raw = token.replace(",", "").replace("−", "-")
    return float(raw), len(raw.partition(".")[2])


def matches(token, value, kind="eq"):
    """Equal after the post's own rounding. A bound (lt, le, gt, ge) holds when the value respects it."""
    if value is None or not math.isfinite(value):
        return False
    post, decimals = parse(token)
    if kind != "eq":
        return {"lt": value < post, "le": value <= post, "gt": value > post, "ge": value >= post}[kind]
    if post and value * post < 0:
        return False
    half, size = 0.5 * 10 ** -decimals, abs(value)  # ties round away from zero: 4.5 is 5, not 4
    return abs(post) - half - 1e-9 <= size < abs(post) + half - 1e-9


def out(kind):
    return PRE if kind in ("selftest", "preflight") else DATA


def extraction(slug):
    """The labelled sentences of a post (control posts were labelled before the push)."""
    name = f"extract/{slug}.json"
    return json.loads((PRE / name if (PRE / name).exists() else DATA / name).read_text())["sentences"]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items))
