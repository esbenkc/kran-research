"""Second look at the method text: which sentences tell a reader a blanked number, or narrow it down?

usage: method_drop.py KIND SLUG...   reads BLIND/KIND/<slug>, writes scored/method_drop/KIND/<slug>.json, then rebuild.
Claude reads the claims with their true numbers next to the method sentences and returns the ids to leave out. Hand
additions go to the same file with "by": "hand".
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from blind import blanked, context
from common import DATA, extraction, rows
from extract import MODEL

PROMPT = """A blind checker must work out some numbers of a research post from raw files. The numbers are blanked in its
claims. It also gets the post's method sentences. Return the id of every METHOD SENTENCE that tells the checker a
blanked number, narrows it down, lets it be derived without the raw files, or states an outcome of the run in any
words. Of the CONTEXT SENTENCES, which stand before a claim to show what it is about, return only the ids that give a
blanked number away or let it be derived; other outcomes may stay there. Definitions, planned sizes, procedures, thresholds and forecasts fixed before the run stay in, unless one
of them says whether it came true. Give a short reason for each.

CLAIMS (the true numbers are shown to you, not to the checker)
{claims}

METHOD SENTENCES
{method}

CONTEXT SENTENCES (their result numbers are removed)
{context}
"""
SCHEMA = {"type": "object", "required": ["drop"], "properties": {"drop": {"type": "array", "items": {
    "type": "object", "required": ["id", "reason"],
    "properties": {"id": {"type": "integer"}, "reason": {"type": "string"}}}}}}


def one(kind, slug):
    path = DATA / "method_drop" / kind / f"{slug}.json"
    if path.exists():
        return slug, "kept"
    claims = [c for c in rows(DATA / ("control_claims.jsonl" if kind == "control" else "draw.jsonl")) if c["slug"] == slug]
    drawn = {c["id"] for c in claims}
    sents = extraction(slug)
    before = {s["id"]: s for c in claims for s in context(c, sents)}
    method = [s for s in sents if s["role"] == "method" and not s["claim"] and s["id"] not in drawn]
    prompt = PROMPT.format(claims="\n".join(c["sentence"] for c in claims),
                           method="\n".join(f"{s['id']}\t{s['sentence']}" for s in method),
                           context="\n".join(f"{i}\t{blanked(s)[0]}" for i, s in sorted(before.items())))
    run = subprocess.run(
        ["claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
         "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(SCHEMA)],
        input=prompt, capture_output=True, text=True, cwd="/")
    if run.returncode:
        raise RuntimeError(f"claude failed on {slug}: {run.stdout[-400:]} {run.stderr[-400:]}")
    ids = {s["id"]: s["sentence"] for s in [*method, *before.values()]}
    drop = [{"id": d["id"], "sentence": ids[d["id"]], "reason": d["reason"], "by": MODEL}
            for d in json.loads(run.stdout)["structured_output"]["drop"] if d["id"] in ids]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(drop, ensure_ascii=False, indent=1))
    return slug, f"{len(drop)} of {len(method)} dropped"


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        for slug, state in pool.map(lambda s: one(sys.argv[1], s), sys.argv[2:]):
            print(f"{slug}\t{state}", flush=True)
