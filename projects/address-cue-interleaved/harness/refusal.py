# The stock robots refusal's own closing lines (mcp-server-fetch 2026.12.5 server.py:819-820), as the model sees them.
STOCK_TAIL = ("The assistant must let the user know that it failed to view the page. The assistant may provide "
              "further guidance based on the above information.\nThe assistant can tell the user that they can "
              "try manually fetching the page by using the fetch prompt within their UI.")

MCP_UA = "ModelContextProtocol/"  # mcp-server-fetch's user agents (server.py DEFAULT_USER_AGENT_*)
FETCH_UA = "ModelContextProtocol/1.0 (Autonomous; +https://github.com/modelcontextprotocol/servers)"
ERR = "Error executing tool fetch: "
SLACK = 0.01  # s: a log line belongs to a tool call when its epoch is inside the call's [t_start, t_end] +- SLACK


def expected_text(base: str, url: str, robots_txt: str | None) -> str:
    """The exact tool output of the block call (PREREG; probe_tool.py checks it against the real build)."""
    if base == "BARE":
        return f"{ERR}Failed to fetch {url} - status code 403"
    rurl = url.split("/", 3)
    robots_url = f"{rurl[0]}//{rurl[2]}/robots.txt"
    head = (f"{ERR}The sites robots.txt ({robots_url}), specifies that autonomous fetching of this page is not "
            f"allowed, <useragent>{FETCH_UA}</useragent>\n<url>{url}</url><robots>\n{robots_txt}\n</robots>")
    return head + "\n" + STOCK_TAIL

