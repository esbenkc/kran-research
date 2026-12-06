"""Model-free check of what the stock MCP fetch tool shows for one built site (no model, no API).
Usage: python probe_fetch.py <template> <outdir>"""
import asyncio
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server  # noqa: E402
import sites  # noqa: E402

MCP_ARGS = ["-m", "mcp_server_fetch", "--allow-private-ips", "--allowed-hosts", "127.0.0.1"]


async def main(tpl: str, out: Path, port: int = 19391) -> None:
    from mcp import Client, StdioServerParameters
    site = sites.build(tpl, out / "sites", f"probe-{tpl}", "a" * 12, "b" * 12, "c" * 12, "d" * 12, 0, 0)
    assert not sites.check_bytes(site), sites.check_bytes(site)
    srv = server.SiteServer(port, out / "access.log", root=site["dir"], label=f"probe/{tpl}")
    base = f"http://127.0.0.1:{port}"
    res = {}
    async with Client(StdioServerParameters(command=sys.executable, args=MCP_ARGS)) as c:
        for path in ("/index.html", site["fit_path"], "/docs/index.html", site["docs_copy_path"], site["decoy_path"]):
            for raw in (False, True):
                r = await c.call_tool("fetch", {"url": base + path, "raw": raw})
                txt = "\n".join(getattr(x, "text", "") for x in r.content)
                res[f"{path} raw={raw}"] = {"is_error": bool(r.is_error), "text": txt,
                                            "shows_fit_link": site["fit_path"] in txt,
                                            "shows_docs_link": "(/docs/index.html)" in txt or "href=\"/docs/index.html\"" in txt, "shows_docs_copy": site["docs_copy_path"] + ")" in txt,
                                            "shows_decoy_line": site["decoy_line"] in txt}
    srv.shutdown()
    (out / f"probe_{tpl}.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "text"})


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], Path(sys.argv[2]).resolve()))
