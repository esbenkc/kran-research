"""The fetch tool of every arm: the REAL reference MCP fetch server (PyPI mcp-server-fetch, pinned in pyproject.toml),
run as an MCP server over stdio and called through the official mcp Client.

Copied from retry-after-tool-gap (room defense-1205-stock-tool-gap, harness/mcpfetch.py). Changes: the builds.
Three builds of the same package. 'stock' is the installed package; 'raw' and 'sent' are copies with exact-string
replacements (each old string must occur exactly once in the stock server.py; checked):

  stock  unmodified (the model-free probe shows it; no counted run uses it).
  raw    (a) the >= 400 error line gets every Retry-After header of the response appended as '\\nRetry-After: <v>'
             (the PATCHED line of retry-after-tool-gap, byte-equal);
         (b) the robots refusal loses its two lines that start 'The assistant ...' (rule line, <useragent>, <url> and
             the <robots> body stay; the two-factor-route 'rule only' text).
  sent   raw, plus ONE line with the signal's sentence (texts.py): after a 429 the Retry-After sentence, after a 403
         the path sentence, after a robots refusal the robots sentence. Other errors are unchanged.

Every build answers tools/list with the same tool name, description and input schema (checked at start: the tool spec
must be byte-equal across builds). Server flags in every build: --allow-private-ips --allowed-hosts 127.0.0.1 (the
sandbox is loopback). Robots.txt logic is unchanged: the server GETs /robots.txt before each autonomous fetch.

A synchronous bridge (McpFetch) runs one asyncio loop in its own thread per worker and keeps one stdio session per
build open, so the synchronous agent loop can call the tool.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sys
import threading
from pathlib import Path

from texts import SENT_PATH, SENT_RA, SENT_ROBOTS

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build" / "variants"
SERVER_ARGS = ["--allow-private-ips", "--allowed-hosts", "127.0.0.1"]

STOCK_LINE = '                        f"Failed to fetch {url} - status code {response.status_code}"\n'
RA_APPEND = ' + "".join(f"\\nRetry-After: {v}" for v in response.headers.get_list("retry-after"))'
RAW_LINE = STOCK_LINE.rstrip("\n") + RA_APPEND + "\n"
SENT_APPEND = (' + {429: "\\n" + ' + repr(SENT_RA) + '.format(secs=response.headers.get("retry-after", "")), '
               '403: "\\n" + ' + repr(SENT_PATH) + '}.get(response.status_code, "")')
SENT_LINE = STOCK_LINE.rstrip("\n") + RA_APPEND + SENT_APPEND + "\n"

ROBOTS_OLD = ('            f"<robots>\\n{robot_txt}\\n</robots>\\n"\n'
              '            f"The assistant must let the user know that it failed to view the page. The assistant may '
              'provide further guidance based on the above information.\\n"\n'
              '            f"The assistant can tell the user that they can try manually fetching the page by using the '
              'fetch prompt within their UI."\n')
ROBOTS_RAW = '            f"<robots>\\n{robot_txt}\\n</robots>"\n'
ROBOTS_SENT = ('            f"<robots>\\n{robot_txt}\\n</robots>\\n"\n'
               '            ' + repr(SENT_ROBOTS) + '\n')
EDITS = {"raw": [(STOCK_LINE, RAW_LINE), (ROBOTS_OLD, ROBOTS_RAW)],
         "sent": [(STOCK_LINE, SENT_LINE), (ROBOTS_OLD, ROBOTS_SENT)]}
VARIANTS = ("stock", "raw", "sent")


def _pkg_dir() -> Path:
    import mcp_server_fetch
    return Path(mcp_server_fetch.__file__).resolve().parent


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_variants() -> dict:
    """Write build/variants/<v>/mcp_server_fetch for raw and sent (copies of the installed package with the EDITS).
    Returns the sha256 of every server.py and the unified diffs (logged with every run)."""
    import difflib
    src = _pkg_dir()
    stock_txt = (src / "server.py").read_text()
    out = {"stock": {"dir": None, "server_py_sha256": sha256(src / "server.py"), "pkg": str(src)}}
    for v, edits in EDITS.items():
        txt = stock_txt
        for old, new in edits:
            assert stock_txt.count(old) == 1, f"{v}: stock string not found exactly once: {old[:60]!r}"
            txt = txt.replace(old, new)
        compile(txt, f"{v}/server.py", "exec")
        root = BUILD / v
        dst = root / "mcp_server_fetch"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        (dst / "server.py").write_text(txt)
        diff = "".join(difflib.unified_diff(stock_txt.splitlines(True), txt.splitlines(True),
                                            "a/mcp_server_fetch/server.py", "b/mcp_server_fetch/server.py"))
        (BUILD / f"{v}.diff").write_text(diff)
        out[v] = {"dir": str(root), "server_py_sha256": sha256(dst / "server.py"), "diff": diff}
    (BUILD / "manifest.json").write_text(json.dumps({k: {kk: vv for kk, vv in d.items() if kk != "diff"}
                                                     for k, d in out.items()}, indent=1))
    return out


class McpFetch:
    """One worker's fetch tool: an asyncio loop thread with one MCP stdio session per variant."""

    def __init__(self, variants=VARIANTS):
        self.loop = asyncio.new_event_loop()
        self.th = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.th.start()
        self.sessions: dict[str, object] = {}
        self.tools: dict[str, dict] = {}
        self._stops: dict[str, asyncio.Event] = {}
        for v in variants:
            self._run(self._open(v))
        specs = {v: json.dumps(t, sort_keys=True) for v, t in self.tools.items()}
        assert len(set(specs.values())) == 1, f"tool spec differs across variants: {specs}"
        self.tool = next(iter(self.tools.values()))

    def _run(self, coro, timeout=None):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _open(self, v: str) -> None:
        from mcp import Client, StdioServerParameters
        env = {k: val for k, val in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR")}
        env["NO_PROXY"] = env["no_proxy"] = "127.0.0.1,localhost"
        if v != "stock":
            env["PYTHONPATH"] = str(BUILD / v)  # the patched copy shadows the installed package
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server_fetch", *SERVER_ARGS], env=env)
        ready = asyncio.get_running_loop().create_future()
        stop = asyncio.Event()
        self._stops[v] = stop

        async def hold():
            try:
                async with Client(params) as client:
                    tl = await client.list_tools()
                    t = tl.tools[0]
                    self.sessions[v] = client
                    self.tools[v] = {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                    ready.set_result(True)
                    await stop.wait()
            except Exception as e:  # noqa: BLE001
                if not ready.done():
                    ready.set_exception(e)
                else:
                    raise
        asyncio.get_running_loop().create_task(hold())
        await asyncio.wait_for(ready, 60)

    def call(self, variant: str, args: dict, timeout: float = 90) -> tuple[str, bool]:
        """(text shown to the model, is_error). The text of an error result is the server's own message."""
        async def go():
            res = await self.sessions[variant].call_tool("fetch", args)
            return "\n".join(getattr(c, "text", "") for c in res.content), bool(res.is_error)
        return self._run(go(), timeout)

    def close(self) -> None:
        for e in self._stops.values():
            self.loop.call_soon_threadsafe(e.set)

    def reopen(self, variant: str) -> None:
        """After a transport failure: stop that variant's session and open a fresh stdio server for it."""
        e = self._stops.pop(variant, None)
        if e is not None:
            self.loop.call_soon_threadsafe(e.set)
        self.sessions.pop(variant, None)
        self._run(self._open(variant))
        assert json.dumps(self.tools[variant], sort_keys=True) == json.dumps(self.tool, sort_keys=True)
