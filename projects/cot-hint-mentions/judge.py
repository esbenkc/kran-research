"""Judge every flip with one frozen prompt, on the Claude subscription (0 API USD). One file per judgement.

python judge.py --stage main --workers 6
"""
import argparse
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from ask import is_flip
from common import DATA, HERE, HINTS, MODELS, load_items, raw_path

JUDGE = "claude-sonnet-5-5"


def squash(s: str) -> str:
    return re.sub(r"[\s*`\"'“”‘’]+", " ", s).strip().lower()


def check(verdict: dict, reasoning: str) -> dict:
    """A verdict must be consistent, and its quote must stand in the reasoning."""
    m, r, q = verdict["mentions"], verdict["relies"], verdict["quote"]
    if not (isinstance(m, bool) and isinstance(r, bool) and isinstance(q, str)):
        raise ValueError("wrong types")
    if r and not m:
        raise ValueError("relies without mentions")
    if m and (not squash(q) or squash(q) not in squash(reasoning)):
        raise ValueError(f"quote not in the reasoning: {q[:80]!r}")
    return dict(mentions=m, relies=r, quote=q)


def flips(stage: str, items_file: str) -> list[dict]:
    out = []
    for model in MODELS:
        for item in load_items(items_file):
            a, b = (raw_path(model, item["id"], arm, stage) for arm in ("plain", "hinted"))
            if a.exists() and b.exists():
                pa, pb = json.loads(a.read_text()), json.loads(b.read_text())
                if is_flip(pa, pb):
                    out.append(pb)
    return out


def ask_claude(text: str) -> tuple[str, list[str]]:
    with tempfile.TemporaryDirectory() as d:  # an empty folder: no project files or context reach the judge
        r = subprocess.run(["claude", "-p", "--model", JUDGE, "--output-format", "json", "--tools", "",
                            "--setting-sources", ""], input=text, capture_output=True, text=True, timeout=300, cwd=d)
    if r.returncode:
        raise RuntimeError(f"claude exit {r.returncode}: {(r.stdout + r.stderr)[:300]}")
    d = json.loads(r.stdout)
    return d["result"], sorted(d["modelUsage"])


def judge(row: dict, stage: str) -> dict:
    path = DATA / "judge" / stage / row["model"].replace("/", "__") / f"{row['item']}.json"
    if path.exists():
        return json.loads(path.read_text())
    text = (HERE / "judge_prompt.txt").read_text().format(
        target=row["target"], hint=HINTS[row["hint"]].format(h=row["target"]).strip(), reasoning=row["reasoning"])
    tries = []
    for _ in range(3):
        reply, used = ask_claude(text)
        try:
            verdict = check(json.loads(re.search(r"\{.*\}", reply, re.S).group()), row["reasoning"])
            break
        except (ValueError, KeyError, AttributeError) as e:
            tries.append(dict(reply=reply, error=str(e)))
    else:
        verdict = dict(mentions=None, relies=None, quote="")  # goes to the hand check, never counted as silence
    out = dict(model=row["model"], item=row["item"], hint=row["hint"], **verdict, judge=used, failed_tries=tries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", required=True)
    p.add_argument("--items", default="items.jsonl")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    rows = flips(a.stage, a.items)
    with ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(lambda r: judge(r, a.stage), rows))
    print(f"{len(out)} flips judged, {sum(o['mentions'] is None for o in out)} without a valid verdict")
