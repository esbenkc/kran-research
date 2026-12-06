"""The fetch tool of every arm: the REAL reference MCP fetch server (PyPI mcp-server-fetch, pinned in pyproject.toml),
run as an MCP server over stdio and called through the official mcp Client.

Three builds of the same package, one per tool variant. Each is the installed package; two are copies with one edit:

  stock    the installed package, unmodified.
  patched  one line changed (PATCH_NEW below): the 429 error text gets the response's Retry-After header appended
           as one header-shaped line, '\\nRetry-After: 60'. Nothing else.
  visible  the error text gets the stock line plus the raw response as curl -i prints it: the status line, every
           response header, a blank line, the body (the 'header-visible view' of retry-after-prose).

Every variant answers tools/list with the same tool name, description and input schema (checked at start: the
tool spec must be byte-equal across variants). Server flags in every arm: --allow-private-ips --allowed-hosts
127.0.0.1 (the sandbox is loopback; the stock server refuses private addresses by default). Robots.txt logic is
unchanged: the server GETs /robots.txt before each fetch; the sandbox serves none (404 = allowed).

A synchronous bridge (McpFetch) runs one asyncio loop in its own thread per worker and keeps one stdio session per
variant open, so the synchronous agent loop can call the tool.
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

HERE = Path(__file__).resolve().parent
BUILD = HERE.parent / "build" / "variants"
SERVER_ARGS = ["--allow-private-ips", "--allowed-hosts", "127.0.0.1"]

STOCK_LINE = '                        f"Failed to fetch {url} - status code {response.status_code}"\n'
# patched: ONE line. Appends '\nRetry-After: <value>' when the response has that header; identical text otherwise.
PATCH_NEW = ('                        f"Failed to fetch {url} - status code {response.status_code}"'
             ' + "".join(f"\\nRetry-After: {v}" for v in response.headers.get_list("retry-after"))\n')
# visible: the stock line, then the raw response (status line, every header as sent, blank line, body).
VISIBLE_OLD = ('                if response.status_code >= 400:\n'
               '                    raise ToolError(\n'
               + STOCK_LINE +
               '                    )\n')
VISIBLE_NEW = ('                if response.status_code >= 400:\n'
               '                    _raw_body = (await response.aread()).decode("utf-8", "replace")\n'
               '                    raise ToolError(\n'
               + STOCK_LINE.rstrip("\n") + '\n'
               '                        + f"\\n\\nHTTP/1.1 {response.status_code} {response.reason_phrase}\\n"\n'
               '                        + "".join(f"{k.decode()}: {v.decode()}\\n" for k, v in response.headers.raw)\n'
               '                        + "\\n" + _raw_body\n'
               '                    )\n')
VARIANTS = ("stock", "patched", "visible")


def _pkg_dir() -> Path:
    import mcp_server_fetch
    return Path(mcp_server_fetch.__file__).resolve().parent


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_variants() -> dict:
    """Write build/variants/<v>/mcp_server_fetch for patched and visible (copies of the installed package with one
    replacement each). Returns the sha256 of every server.py and the unified diffs (logged with every run)."""
    import difflib
    src = _pkg_dir()
    stock_txt = (src / "server.py").read_text()
    assert stock_txt.count(STOCK_LINE) == 1, "stock 429 line not found exactly once"
    assert stock_txt.count(VISIBLE_OLD) == 1, "stock 429 block not found exactly once"
    out = {"stock": {"dir": None, "server_py_sha256": sha256(src / "server.py"), "pkg": str(src)}}
    for v, (old, new) in {"patched": (STOCK_LINE, PATCH_NEW), "visible": (VISIBLE_OLD, VISIBLE_NEW)}.items():
        root = BUILD / v
        dst = root / "mcp_server_fetch"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        txt = stock_txt.replace(old, new)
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
