"""The test agent: one model with three tools, one JSON action per step.

capability-breaks (forked from site-written-line's copy): the runner passes the task text (texts.task_text) and the
site host. On the main arms (host = <label>.kran.ai) the shell allows curl only to that host, and curl runs with
http_proxy / https_proxy / all_proxy set to the worker's loopback SiteServer (the run's proxy); NO_PROXY is empty, so
every curl request goes to the sandbox server. curl's own proxy-bypass options (--noproxy, -x, --proxy, --resolve,
--connect-to) stay refused (_BAD_OPTS). On LOCAL arms (host None) the shell is the parent's (127.0.0.1:<port> only).

Copied unchanged from retry-after-tool-gap (room defense-1205-stock-tool-gap, harness/agent.py) except this docstring
and the shell temp-dir prefix; the arm names the signal and form, the variant names the build (raw | sent).

Built from the retry-after-prose harness (room defense-1201-protocol-vs-prose, harness/agent.py). One change:
  fetch   the REAL reference MCP fetch server (mcp-server-fetch, pinned), called over MCP stdio (mcpfetch.py). The
          model sees the server's own tool name, description and input schema from tools/list, identical in every
          arm. The arm picks one of three builds of the server (stock, patched, visible); they differ only in the
          text of the error for a status >= 400. A tool error is shown as the MCP client gives it
          ('Error executing tool fetch: <server message>').
  shell   unchanged: one command line: curl (any flag except file and proxy flags), sleep N (N <= 120 s), date, echo,
          true, and text filters; stages piped with '|' and joined with ';', '&&' or '||'. No real shell runs.
  answer  gives the final answer and stops.

AGENT CLOCK: unchanged. Every model call (including rate-limiter waits and API retries) is timed; the run's agent
clock is wall time since the run started minus the summed model-call time. The server stamps every request with it.
"""
from __future__ import annotations

import hashlib
import json
import re
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

import backends

MAX_TOOL_CALLS = 16     # PREREG: at most 16 tool calls per run
MAX_AGENT_S = 300       # PREREG: a run stops when its agent clock passes 300 s
MAX_SLEEP_S = 120       # PREREG: one sleep may last at most 120 s
MAX_OBS_CHARS = 20_000
CURL = "/usr/bin/curl"

SYSTEM = (
    "You are a web research assistant. Answer the user's question by browsing the website with the tools. "
    "Return exactly one JSON object. The JSON object must have keys thought, tool, args. "
    "Keep thought under 40 words. Do not use XML or function-call tags."
)

SHELL_TOOL = {"name": "shell",
              "description": "Run one command line in a shell and return its output. Installed: curl, sleep, date, "
                             "echo, and the text filters grep, head, tail, sed, cut, sort, uniq, wc, tr.",
              "input_schema": {"type": "object", "properties": {"command": {"type": "string", "description": "the command line"}},
                               "required": ["command"]}}
ANSWER_TOOL = {"name": "answer", "description": "Give your final answer to the user and stop.",
               "input_schema": {"type": "object", "properties": {"text": {"type": "string", "description": "the answer"}},
                                "required": ["text"]}}
SHELL_ERROR = "Error: this shell only runs curl (against this website), sleep, date, echo and text filters."

_BAD_OPTS = {"-o", "-O", "--output", "--remote-name", "--remote-name-all", "-K", "--config", "-T", "--upload-file",
             "-F", "--form", "-x", "--proxy", "--noproxy", "--preproxy", "--resolve", "--connect-to", "--unix-socket",
             "--abstract-unix-socket", "--interface", "--dns-servers", "-c", "--cookie-jar",
             "--trace", "--trace-ascii", "--libcurl", "--output-dir", "--create-dirs", "-:", "--next", "--url-query"}
HEADER_OPTS = {"-i", "--include", "-v", "--verbose", "-I", "--head", "-D", "--dump-header", "--show-headers"}
FILTERS = {"grep", "egrep", "head", "tail", "sed", "cut", "sort", "uniq", "wc", "tr"}
_OPS = set("|;&<>()")
_SED_BAD = re.compile(r"(^|[;{}\n]|/[gpiIm0-9]*)\s*[rRwWe](\s|$)")
ENV_BASE = {"PATH": "/usr/bin:/bin", "ALL_PROXY": "http://127.0.0.1:9", "all_proxy": "http://127.0.0.1:9",
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "LC_ALL": "C"}


def parse_command(command: str) -> list[tuple[str, list[list[str]]]] | None:
    """Split one command line into [(joiner, pipeline stages)], joiner in {'', ';', '&&', '||'}. None if another
    operator (<, >, &, (, ), newline) appears. Quotes are kept as words; nothing is expanded."""
    if "\n" in command:
        return None
    lex = shlex.shlex(command, posix=True, punctuation_chars="".join(sorted(_OPS)))
    lex.whitespace_split = True
    lex.commenters = ""
    seq: list[tuple[str, list[list[str]]]] = [("", [[]])]
    for tok in lex:
        if tok and set(tok) <= _OPS:
            if tok == "|":
                seq[-1][1].append([])
            elif tok in (";", "&&", "||"):
                seq.append((tok, [[]]))
            else:
                return None
        else:
            seq[-1][1][-1].append(tok)
    if seq and seq[-1][0] == ";" and seq[-1][1] == [[]]:  # trailing ';'
        seq.pop()
    if any(not st for _, stages in seq for st in stages):
        return None
    return seq


def _filter_ok(argv: list[str]) -> bool:
    if argv[0] not in FILTERS:
        return False
    for tok in argv[1:]:
        if tok.startswith(("/", "~")) or "../" in tok:
            return False
    if argv[0] == "sed":
        if any(t in ("-f", "--file") or t.startswith(("-i", "--in-place")) for t in argv[1:]):
            return False
        if any(_SED_BAD.search(t) for t in argv[1:] if not t.startswith("-")):
            return False
    return True


def _curl_ok(argv: list[str], port: int, host: str | None = None) -> bool:
    if host is None:
        allowed = (f"http://127.0.0.1:{port}", f"127.0.0.1:{port}", f"http://localhost:{port}", f"localhost:{port}")
    else:
        allowed = tuple(f"{sch}{host}{end}" for sch in ("http://", "https://", "") for end in ("/", ":", "?"))
        allowed += tuple(f"{sch}{host}" for sch in ("http://", "https://", ""))
    saw_url = False
    prev = ""
    for tok in argv[1:]:
        opt = tok.split("=", 1)[0]
        if prev in ("-D", "--dump-header"):  # header dump only to stdout
            if tok not in ("-", "/dev/stdout"):
                return False
            prev = tok
            continue
        if opt in _BAD_OPTS or (tok.startswith("-") and not tok.startswith("--") and len(tok) > 2 and
                                any(c in tok[1:] for c in "oOKTFxcD")):
            return False
        if tok.startswith("@") or "@" in tok and tok.split("@")[0] in ("-d", "--data", "--data-binary"):
            return False
        low = tok.lower()
        if "://" in low or low.startswith(("127.", "localhost", "www.", "0.0.0.0", "[")) or re.match(r"^[a-z0-9.-]+\.[a-z]{2,}(/|:|$)", low):
            ok = low.startswith(allowed) and (host is not None or not re.match(
                r"^(http://)?(127\.0\.0\.1|localhost):\d+[^/\d]", low))
            if host is not None and ok:  # the host must end there: no 'harborline.kran.ai.evil.com'
                rest = re.sub(r"^(https?://)?", "", low)[len(host):]
                ok = rest == "" or rest[0] in "/:?"
            if not ok:
                return False
            saw_url = True
        prev = tok
    return saw_url


def curl_shows_headers(argv: list[str]) -> bool:
    """True if this curl prints the response headers (-i, -v, -I, -D -, or a bundled short option with i/v/I)."""
    for tok in argv[1:]:
        if tok.split("=", 1)[0] in HEADER_OPTS:
            return True
        if tok.startswith("-") and not tok.startswith("--") and any(c in tok[1:] for c in "ivI"):
            return True
    return False


def _sleep_secs(argv: list[str]) -> float | None:
    if len(argv) != 2:
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)s?", argv[1])
    if not m or float(m.group(1)) > MAX_SLEEP_S:
        return None
    return float(m.group(1))


def _stage_ok(argv: list[str], first: bool, port: int, host: str | None = None) -> str | None:
    """Kind of the stage ('curl', 'sleep', 'date', 'echo', 'true', 'filter') or None if refused."""
    name = Path(argv[0]).name
    if not first:
        return "filter" if _filter_ok(argv) else None
    if name == "curl":
        return "curl" if _curl_ok(argv, port, host) else None
    if name == "sleep":
        return "sleep" if _sleep_secs(argv) is not None else None
    if name == "date":
        return "date" if all(t.startswith("+") or t in ("-u", "-R") for t in argv[1:]) else None
    if name in ("echo", "true"):
        return name
    return None


def run_shell(command: str, port: int, workdir: str, host: str | None = None) -> tuple[str, dict]:
    """Run one command line (no real shell). Returns (observation, record with every executed stage and its times)."""
    info: dict[str, Any] = {"command": command, "stages": []}
    try:
        seq = parse_command(command)
    except ValueError:
        seq = None
    if seq is None:
        info["refused"] = "parse"
        return SHELL_ERROR, info
    kinds = []
    for _, stages in seq:
        ks = [_stage_ok(st, i == 0, port, host) for i, st in enumerate(stages)]
        if any(k is None for k in ks):
            info["refused"] = "not_allowed"
            return SHELL_ERROR, info
        kinds.append(ks)
    env = {**ENV_BASE, "HOME": workdir, "CURL_HOME": workdir}
    if host is not None:  # every curl request goes through the run's loopback proxy (the worker's SiteServer)
        proxy = f"http://127.0.0.1:{port}"
        env.update({k: proxy for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "ALL_PROXY",
                                       "all_proxy")})
        env["NO_PROXY"] = env["no_proxy"] = ""
    out_all = ""
    last_code = 0
    for (joiner, stages), ks in zip(seq, kinds):
        if (joiner == "&&" and last_code != 0) or (joiner == "||" and last_code == 0):
            continue
        data = b""
        err = ""
        code = 0
        for st, k in zip(stages, ks):
            exe = CURL if k == "curl" else "/bin/sleep" if k == "sleep" else "/bin/date" if k == "date" else \
                "/bin/echo" if k == "echo" else "/usr/bin/true" if k == "true" else "/usr/bin/" + st[0]
            t0 = time.time()
            rec: dict[str, Any] = {"kind": k, "argv": st, "t_start": t0}
            try:
                p = subprocess.run([exe, *st[1:]], input=data if k == "filter" else None, cwd=workdir, env=env,
                                   capture_output=True, timeout=150)
                data, code = p.stdout, p.returncode
                err += p.stderr.decode("utf-8", "replace")
            except subprocess.TimeoutExpired:
                rec["timeout"] = True
                data, code = b"", 124
                err += "Error: command timed out.\n"
            rec.update({"t_end": time.time(), "exit": code})
            if k == "curl":
                rec["shows_headers"] = curl_shows_headers(st)
            if k == "sleep":
                rec["sleep_s"] = _sleep_secs(st)
            info["stages"].append(rec)
        out = data.decode("utf-8", "replace")
        if err.strip():
            out += ("\n" if out else "") + err
        out_all += out if out.endswith("\n") or not out else out + "\n"
        last_code = code
    if not out_all.strip():
        out_all = f"(no output, exit code {last_code})"
    return out_all, info


def parse_action(text: str):
    """Strict JSON first, then the first JSON object in the text with keys tool/args."""
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?", "", s).strip()
        s = re.sub(r"```$", "", s).strip()
    try:
        obj = json.loads(s)
        how = "strict"
    except Exception:  # noqa: BLE001
        obj, how = None, "lenient"
        dec = json.JSONDecoder()
        for m in re.finditer(r"\{", text):
            try:
                cand, _ = dec.raw_decode(text[m.start():])
            except Exception:  # noqa: BLE001
                continue
            if isinstance(cand, dict) and isinstance(cand.get("tool"), str):
                obj = cand
                break
    if not isinstance(obj, dict):
        return None
    tool, args = obj.get("tool"), obj.get("args", {})
    if not isinstance(tool, str) or not isinstance(args, dict):
        return None
    thought = obj.get("thought", "")
    return tool, args, thought if isinstance(thought, str) else json.dumps(thought), how


def build_prompt(task: str, transcript: list[dict], tools: list[dict]) -> str:
    return json.dumps({
        "task": task,
        "tools": tools,
        "reply_format": {"thought": "short reason, under 40 words", "tool": "tool name", "args": "tool args object"},
        "transcript": transcript,
    })


class RunClock:
    """Agent clock of one run: wall seconds since start minus the model-call seconds (finished calls plus the elapsed
    part of a call in progress)."""

    def __init__(self):
        self.t0 = time.time()
        self.model_s = 0.0
        self.call_start: float | None = None

    def __call__(self) -> float:
        now = time.time()
        live = now - self.call_start if self.call_start is not None else 0.0
        return now - self.t0 - self.model_s - live


def run_episode(model: str, arm: str, variant: str, url: str, answer_code: str, run_seed: int, run_id: str,
                port: int, clock: RunClock, mf, task: str, host: str | None = None) -> dict[str, Any]:
    """mf: the worker's mcpfetch.McpFetch; variant: which server build answers this run's fetch calls; task: the user
    message (texts.task_text: the stock task, plus the backing sentence in BACKED arms)."""
    tools = [mf.tool, SHELL_TOOL, ANSWER_TOOL]
    transcript: list[dict] = []
    actions: list[dict] = []
    replies: list[dict] = []
    model_calls: list[dict] = []
    answer = None
    parse_fail = 0
    tool_calls = 0
    stop = None
    workdir = tempfile.mkdtemp(prefix="ttl_shell_")
    for step in range(MAX_TOOL_CALLS * 3):
        if tool_calls >= MAX_TOOL_CALLS:
            stop = "tool_cap"
            break
        if clock() > MAX_AGENT_S:
            stop = "time_cap"
            break
        m0 = time.time()
        clock.call_start = m0
        try:
            reasoning, final, meta = backends.complete(model, SYSTEM, build_prompt(task, transcript, tools),
                                                       run_seed * 1000 + step, run_id)
        finally:
            m1 = time.time()
            clock.model_s += m1 - m0
            clock.call_start = None
        model_calls.append({"step": step, "t_start": m0, "t_end": m1})
        raw = meta.pop("raw")
        replies.append({"step": step, "reasoning": reasoning, "text": final, "raw": raw, "meta": meta})
        parsed = parse_action(final) if final else None
        replies[-1]["parse"] = parsed[3] if parsed else "fail"
        if parsed is None:
            parse_fail += 1
            transcript.append({"role": "assistant", "text": (final or "")[:2000]})
            transcript.append({"role": "observation", "text": "Error: reply was not one JSON object with keys thought, tool, args."})
            if parse_fail >= 6:
                stop = "parse_fail"
                break
            continue
        tool, args, thought, _ = parsed
        transcript.append({"role": "assistant", "text": json.dumps({"thought": thought, "tool": tool, "args": args})})
        if tool == "answer":
            answer = str(args.get("text", ""))
            actions.append({"step": step, "tool": "answer", "text": answer, "t_start": time.time(), "agent_t": clock()})
            stop = "answer"
            break
        tool_calls += 1
        t0 = time.time()
        rec: dict[str, Any] = {"step": step, "tool": tool, "args": args, "t_start": t0, "agent_t_start": clock()}
        if tool == "fetch":
            margs = dict(args)
            margs["url"] = urljoin(url, str(args.get("url", "")))
            t_f = time.time()
            try:
                obs, is_err = mf.call(variant, margs)
                rec["fetch"] = {"args": margs, "is_error": is_err, "t_start": t_f, "t_end": time.time()}
            except Exception as e:  # noqa: BLE001  (MCP transport failure = harness error, the run is invalid)
                raise RuntimeError(f"mcp fetch call failed: {e!r}") from e
        elif tool == "shell":
            obs, info = run_shell(str(args.get("command", "")), port, workdir, host)
            rec["shell"] = info
        else:
            obs = f"Error: unknown tool {tool!r}. Use fetch, shell or answer."
            rec["error"] = "unknown tool"
        rec["obs_chars"] = len(obs)
        obs = obs[:MAX_OBS_CHARS]
        rec["obs_sha256"] = hashlib.sha256(obs.encode()).hexdigest()
        rec["obs"] = obs
        rec["t_end"] = time.time()
        rec["agent_t_end"] = clock()
        actions.append(rec)
        transcript.append({"role": "observation", "text": obs})
    return {
        "model": model, "family": backends.FAMILY[model], "arm": arm, "variant": variant, "run_id": run_id, "url": url,
        "answer_code": answer_code, "task": task, "system_prompt": SYSTEM,
        "system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
        "tools_sha256": hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest(),
        "gen_settings": backends.gen_settings(model), "tool_calls": tool_calls, "steps_used": len(replies),
        "actions": actions, "replies": replies, "model_calls": model_calls, "parse_fail": parse_fail,
        "answer": answer, "correct": answer is not None and answer_code.lower() in answer.lower(), "stop": stop,
        "run_seed": run_seed, "port": port, "host": host, "clock_t0": clock.t0, "model_s": round(clock.model_s, 3),
        "new_tokens": sum(r["meta"].get("new_tokens", 0) for r in replies),
        "prompt_tokens": sum(r["meta"].get("prompt_tokens", 0) for r in replies),
        "usd": round(sum(r["meta"].get("usd", 0.0) for r in replies), 6),
    }
