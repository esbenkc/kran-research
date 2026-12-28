"""The fetch tool of every arm: the REAL reference MCP fetch server (PyPI mcp-server-fetch, pinned in pyproject.toml),
run as an MCP server over stdio and called through the official mcp Client.

Forked from site-written-line (room defense-1209-site-written-line, harness/mcpfetch.py). Changes: no patched builds;
every arm runs the unmodified installed package. Two sessions per worker, same code, different server flags:

  stock   the main arms (site on <label>.kran.ai, never resolved outside: NXDOMAIN, checked at start by sites.py):
          --allow-private-ips --allowed-hosts *.kran.ai --proxy-url http://127.0.0.1:<worker port>
          Every request (robots.txt, the page) goes to the worker's own SiteServer as an absolute-form proxy request.
          *.kran.ai is the only allowed host, so the tool can reach nothing else.
  local   the localhost bridge arms (<arm>_LOCAL, site on http://127.0.0.1:<port>, the parent's setting):
          --allow-private-ips --allowed-hosts 127.0.0.1 (site-written-line's flags, no proxy).

Every session answers tools/list with the same tool name, description and input schema (checked at start: the tool
spec must be byte-equal across sessions). Robots.txt logic is unchanged: the server GETs /robots.txt before each
autonomous fetch.

A synchronous bridge (McpFetch) runs one asyncio loop in its own thread per worker and keeps one stdio session per
variant open, so the synchronous agent loop can call the tool.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

HOST_SUFFIX = "kran.ai"
VARIANTS = ("stock", "local")


def server_args(variant: str, port: int) -> list[str]:
    if variant == "local":
        return ["--allow-private-ips", "--allowed-hosts", "127.0.0.1"]
    return ["--allow-private-ips", "--allowed-hosts", f"*.{HOST_SUFFIX}", "203.0.113.7", "10.0.0.7", "--proxy-url", f"http://127.0.0.1:{port}"]


def _pkg_dir() -> Path:
    import mcp_server_fetch
    return Path(mcp_server_fetch.__file__).resolve().parent


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_variants() -> dict:
    """The manifest logged with every run: the installed server.py hash (the same code for both variants)."""
    src = _pkg_dir()
    h = sha256(src / "server.py")
    return {v: {"dir": None, "server_py_sha256": h, "pkg": str(src), "args": server_args(v, 0)} for v in VARIANTS}


class McpFetch:
    """One worker's fetch tool: an asyncio loop thread with one MCP stdio session per variant."""

    def __init__(self, port: int, variants=VARIANTS):
        self.port = port  # the worker's SiteServer port (the proxy of the 'stock' session)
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
        env["NO_PROXY"] = env["no_proxy"] = ""
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server_fetch", *server_args(v, self.port)],
                                       env=env)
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
