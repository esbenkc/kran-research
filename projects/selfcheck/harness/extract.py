"""Fixed extractor: label every prose sentence of a post and its numbers, then list its number claims.

usage: extract.py [--pre] SLUG...   -> scored/extract/<slug>.json (--pre: data/extract, control posts only)
Claude sees numbered sentences and numbered number tokens and returns labels only, so it cannot reword a sentence.
"""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from common import DATA, NOTES, PRE, front, sentences, tokens

MODEL = "claude-opus-5-6"
CHUNK = 40
PROMPT = """You label the sentences of a research post and the numbers in them. Each line is one sentence: its id, then the sentence. Every number is
marked like ⟦k:text⟧, where k is its index in that sentence.

For every sentence return:
- "role": "method" if it only says what was planned, built, run, measured or defined. "finding" if any part of it states,
  sums up, explains or hints at an outcome of this post's run, also in words without a number ("the model never
  retried", "the guess failed", "both controls held"). "other" for background, motivation, other work and advice.
  When in doubt between method and finding, use "finding".
- "result": the indices of all numbers that are RESULTS of this post's own run: measured or computed from its data
  (a count found, a share, mean, difference, interval end, AUROC, ratio, p-value, measured time or cost).
  NOT results: design constants (planned n, seeds, layers, learning rate, steps, thresholds and predictions fixed
  before the run, model sizes, dates, versions, budgets), ordinals and names ("run 1", "Figure 1", "Qwen3-0.6B"),
  numbers from another paper or an earlier post, and denominators that were planned.
- "claim": true if the sentence states a count, share, mean, interval or threshold result from this post's own run,
  so "result" is not empty. False for method, background, predictions and results of other work.
- "type": for a claim, "interval" if it gives an interval's two ends, else "share" for a percentage, rate or
  proportion, else "count" for a whole number of things, else "other".
- "bounds": for each result number that is only a bound on the measured value, its index and "lt" (under, below, less than),
  "le" (at most, within, up to), "gt" (over, above, more than) or "ge" (at least). "About" and "almost" are not bounds.

SENTENCES
"""
SCHEMA = {
    "type": "object", "required": ["sentences"], "properties": {"sentences": {"type": "array", "items": {
        "type": "object", "required": ["id", "role", "claim", "type", "result", "bounds"], "properties": {
            "id": {"type": "integer"}, "role": {"enum": ["method", "finding", "other"]}, "claim": {"type": "boolean"},
            "type": {"enum": ["interval", "share", "count", "other", "none"]},
            "result": {"type": "array", "items": {"type": "integer"}},
            "bounds": {"type": "array", "items": {"type": "object", "required": ["index", "kind"], "properties": {
                "index": {"type": "integer"}, "kind": {"enum": ["lt", "le", "gt", "ge"]}}}}}}}}}


def marked(sentence):
    out, last = "", 0
    for k, (a, b, text) in enumerate(tokens(sentence)):
        out += sentence[last:a] + f"⟦{k}:{text}⟧"
        last = b
    return out + sentence[last:]


def label(batch):
    """Labels for [(id, sentence)], checked against the tokens that exist."""
    prompt = PROMPT + "\n".join(f"{i}\t{marked(s)}" for i, s in batch)
    run = subprocess.run(
        ["claude", "-p", "--model", MODEL, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
         "--no-session-persistence", "--output-format", "json", "--json-schema", json.dumps(SCHEMA)],
        input=prompt, capture_output=True, text=True, cwd="/")
    if run.returncode:
        raise RuntimeError(f"claude failed: {run.stdout[-400:]} {run.stderr[-400:]}")
    got = {r["id"]: r for r in json.loads(run.stdout)["structured_output"]["sentences"]}
    if set(got) != {i for i, _ in batch}:
        raise RuntimeError(f"labels for other sentences than asked: {set(got) ^ {i for i, _ in batch}}")
    for i, s in batch:
        if any(not 0 <= k < len(tokens(s)) for k in got[i]["result"]):
            raise RuntimeError(f"sentence {i}: label for a number that does not exist")
    return got


def extract(slug, text):
    sents = sentences(front(text)[1])
    numbered = list(enumerate(sents))
    labels = {}
    for a in range(0, len(numbered), CHUNK):
        labels |= label(numbered[a:a + CHUNK])
    out = []
    for i, s in enumerate(sents):
        lab = labels[i]
        result = sorted(set(lab["result"]))
        claim = bool(lab["claim"] and result)
        out.append({"id": i, "sentence": s, "role": lab["role"], "claim": claim, "type": lab["type"] if claim else "none",
                    "result": result, "bounds": {str(b["index"]): b["kind"] for b in lab["bounds"] if b["index"] in result}})
    return {"slug": slug, "model": MODEL, "sentences": out}


def main(slugs, base):
    (base / "extract").mkdir(parents=True, exist_ok=True)

    def one(slug):
        path = base / "extract" / f"{slug}.json"
        if not path.exists():  # a saved extraction is final
            path.write_text(json.dumps(extract(slug, (NOTES / f"{slug}.md").read_text()),
                                       ensure_ascii=False, indent=1))
        return slug, sum(r["claim"] for r in json.loads(path.read_text())["sentences"])

    with ThreadPoolExecutor(6) as pool:
        for slug, n in pool.map(one, slugs):
            print(f"{slug}\t{n} claims", flush=True)


if __name__ == "__main__":
    pre = sys.argv[1] == "--pre"
    main(sys.argv[2:] if pre else sys.argv[1:], PRE if pre else DATA)
