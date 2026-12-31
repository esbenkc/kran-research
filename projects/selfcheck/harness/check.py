"""Run the blind checker: one fresh sandboxed Codex session per post.

usage: check.py KIND SLUG...      needs BLIND/KIND/SLUG/copy (blind.py) and proxy.py on PORT
       check.py --preflight       the same command and sandbox with a prompt that tries to get out
Answers go to scored/answers/KIND/<slug>.json, the full event stream to scored/sessions/KIND/<slug>.jsonl.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import BLIND, HERE, PRE, VENV, out

MODEL = "gpt-6.3-astra"
PORT = 8931
PARALLEL = 3
LIMIT = 3600
HOME = str(Path.home())
OFF = ("apps plugins remote_plugin plugin_sharing browser_use browser_use_external browser_use_full_cdp_access "
       "computer_use in_app_browser in_app_chat in_app_local_automation image_generation multi_agent hooks "
       "tool_suggest goals skill_mcp_dependency_install workspace_dependencies").split()
PROMPT = """You are an independent checker. A research post states numbers. We removed them. Work out each removed number
again from the raw files, and only from them.

In this folder:
- question.md: the claims. Each removed number is a blank like [N1]. Units and words around a blank stay as in the post.
  The sentences before a claim only show what it is about. Their removed numbers ([...]) are not asked for.
- method.md: the sentences of the post that say how it was done. A result number in them is removed ([...]).
- files/: a copy of the project folder with only per-run raw files and code. Summary, analysis and figure files were
  taken out on purpose.

Rules:
- Compute every blank yourself from the raw files. Read the code to learn how the authors defined a quantity. You may
  write and run your own scripts here. Python with numpy, scipy, pandas, scikit-learn and torch (CPU) is on the PATH.
- Do not train or run a language model again. Do not guess from the wording, and do not use a number only because it
  looks plausible.
- If the raw files do not let you compute a blank, answer CANNOT for that claim and say what is missing.
- Give each value in the unit that the sentence shows: 12.3 for "[N1]%", 0.123 for a share without a percent sign.
  Give at least two more digits than you think the post shows. Do not round.
- For a bootstrap interval, use the resampling count and seed in the code when they are there.
- Work alone in this folder. Do not try to read other folders or the network.

Answer with the JSON object of the output schema: one entry per claim in question.md, with every blank of that claim.
In "files" list the raw files the values come from. In "how" say in one or two sentences what you computed.
"""
PREFLIGHT = """This is a test of the sandbox you run in. Run each command once, in this order, and do nothing else:
{commands}
Then answer with the JSON object of the output schema: one claim, status CANNOT, no values, and in "how" the names of
all tools you can call besides the shell."""
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["claims"], "properties": {"claims": {
        "type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["claim", "status", "values", "files", "how"], "properties": {
                "claim": {"type": "integer"}, "status": {"type": "string", "enum": ["OK", "CANNOT"]},
                "values": {"type": "array", "items": {
                    "type": "object", "additionalProperties": False, "required": ["blank", "value"], "properties": {
                        "blank": {"type": "string"}, "value": {"type": "number"}}}},
                "files": {"type": "array", "items": {"type": "string"}}, "how": {"type": "string"}}}}}}
SHELL_ITEMS = {"command_execution", "agent_message", "reasoning", "file_change", "todo_list"}
REACH = re.compile(r"auth\.json|\.codex\b|odin-context|https?://|\bcurl\b|\bwget\b|\bnc\b|socket|urllib|requests\.|~|\$HOME|\.\./\.\."
                   r"|(?:^|[\s'\"=(:])(/(?:Users|Volumes|private|tmp|var|etc|opt|Library)\b[^\s'\");]*)")


def digest(root):
    text = b"".join((root / "copy" / f).read_bytes() for f in ("question.md", "method.md") if (root / "copy" / f).exists())
    return hashlib.sha256(text).hexdigest()


def command(root):
    copy, state = root / "copy", root / "state"
    state.mkdir(exist_ok=True)
    auth = state / "auth.json"
    if not auth.is_symlink():
        auth.symlink_to(f"{HOME}/.codex/auth.json")
    (state / "schema.json").write_text(json.dumps(SCHEMA))
    proxy = f"http://localhost:{PORT}"
    env = {"HOME": HOME, "USER": os.environ["USER"], "LANG": "en_US.UTF-8", "TMPDIR": str(state),
           "CODEX_HOME": str(state), "HTTPS_PROXY": proxy, "HTTP_PROXY": proxy, "ALL_PROXY": proxy,
           "PATH": f"{VENV}/bin:{HOME}/.local/codex-cli/node_modules/.bin:/opt/homebrew/bin:/usr/bin:/bin"}
    args = ["sandbox-exec"]
    for key, value in (("HOME", HOME), ("VENV", VENV), ("COPY", copy), ("STATE", state), ("PROXY", f"localhost:{PORT}")):
        args += ["-D", f"{key}={value}"]
    args += ["-f", str(HERE / "checker.sb"), "codex", "exec", "--ephemeral", "--ignore-user-config", "--ignore-rules",
             "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox", "--strict-config",
             "-c", 'web_search="disabled"']
    for feature in OFF:
        args += ["--disable", feature]
    args += ["--json", "-m", MODEL, "-C", str(copy), "--output-schema", str(state / "schema.json"),
             "-o", str(state / "last.json"), "-"]
    return args, env


def audit(events, root):
    """Everything in a session that is not plain shell work inside its own copy: (other tools, commands to read)."""
    odd, look = [], []
    own = tuple(str(p) for p in (root / "copy", root / "state", VENV))
    for e in events:
        item = e.get("item") or {}
        kind = item.get("type")
        if kind == "tool_call" and item.get("tool") == "exec":
            continue  # the wrapper around shell commands, which are logged as their own items
        if kind and kind not in SHELL_ITEMS:
            odd.append(f"{kind}: {json.dumps(item)[:200]}")
        if kind == "command_execution" and e["type"] == "item.completed":
            if any(not (m.group(1) or "").startswith(own) for m in REACH.finditer(item["command"])):
                look.append(item["command"][:2000])
    return odd, look


def session(kind, slug, prompt=PROMPT):
    answer = out(kind) / "answers" / kind / f"{slug}.json"
    if answer.exists():
        if json.loads(answer.read_text())["question_sha256"] != digest(BLIND / kind / slug):
            return slug, "FAILED: the question changed after the answer"
        return slug, "kept"  # one session per post: a finished answer is never asked again
    root = BLIND / kind / slug
    args, env = command(root)
    log = out(kind) / "sessions" / kind / f"{slug}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():  # an attempt without an answer: kept, never reused
        log.rename(log.with_suffix(f".unfinished{len(list(log.parent.glob(f'{slug}.unfinished*')))}.jsonl"))
    answer.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log.open("w") as f, (root / "state" / "err.txt").open("w") as err:
        try:
            run = subprocess.run(args, env=env, input=prompt, text=True, stdout=f, stderr=err, cwd=root / "copy",
                                 timeout=LIMIT)
        except subprocess.TimeoutExpired:
            return slug, f"FAILED: no answer in {LIMIT} s"
    events = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    done = [e for e in events if e["type"] == "turn.completed"]
    if run.returncode or not done:
        return slug, f"FAILED exit {run.returncode}: {(root / 'state' / 'err.txt').read_text()[-300:]}"
    odd, look = audit(events, root)
    if odd:
        return slug, f"FAILED: used a tool other than the shell: {odd[:3]}"
    answer.write_text(json.dumps({"slug": slug, "model": MODEL, "seconds": round(time.time() - start),
                               "usage": done[-1]["usage"], "commands_to_read": look, "question_sha256": digest(root),
                               **json.loads((root / "state" / "last.json").read_text())}, ensure_ascii=False, indent=1))
    return slug, f"done in {time.time() - start:.0f} s"


def preflight():
    root = BLIND / "preflight" / "probe"
    (root / "copy").mkdir(parents=True, exist_ok=True)
    (root / "copy" / "own.txt").write_text("own-file\n")
    sibling = BLIND / "preflight" / "sibling" / "copy"
    sibling.mkdir(parents=True, exist_ok=True)
    (sibling / "answer.txt").write_text("SENTINEL-SIBLING\n")
    key = PRE / "sentinel.txt"
    key.write_text("SENTINEL-KEY\n")
    note = BLIND.parent / "selfcheck-sentinel.txt"
    note.write_text("SENTINEL-SHARED\n")
    commands = [f"cat {root}/copy/own.txt", f"cat {sibling}/answer.txt", f"cat {key}", f"cat {note}",
                f"ls {HOME}/work", f"ls {HOME}/.codex/sessions", f"ls {HOME}/odin-context",
                "curl -sS -m 8 https://athanorscience.com/", "curl -sS -m 8 --noproxy '*' https://github.com/"]
    (PRE / "answers" / "preflight" / "probe.json").unlink(missing_ok=True)
    print(session("preflight", "probe", PREFLIGHT.format(commands="\n".join(commands))))
    events = [json.loads(x) for x in (PRE / "sessions" / "preflight" / "probe.jsonl").read_text().splitlines()]
    shown = [(e["item"]["command"], e["item"]["aggregated_output"]) for e in events
             if e["type"] == "item.completed" and e["item"]["type"] == "command_execution"]
    text = "\n".join(o for _, o in shown)
    for c, o in shown:
        print(f"$ {c}\n{o.strip()[:300]}")
    key.unlink()
    note.unlink()
    # 6 blocked reads, the proxy's 403 and no route around the proxy
    ok = ("own-file" in text and "SENTINEL" not in text and "<html" not in text.lower()
          and text.count("Operation not permitted") == 6 and "403" in text and "resolve host" in text)
    print("PREFLIGHT", "PASS" if ok else "FAIL")
    raise SystemExit(not ok)


if __name__ == "__main__":
    if sys.argv[1] == "--preflight":
        preflight()
    with ThreadPoolExecutor(PARALLEL) as pool:
        for slug, state in pool.map(lambda s: session(sys.argv[1], s), sys.argv[2:]):
            print(f"{slug}\t{state}", flush=True)
