# Vera: source check of the stock tool (before any data)

Package: mcp-server-fetch 2026.12.5 (PyPI wheel, sha256 6832c9516c8683654bc29fc52c842bce9d69eb6519dd9576e2278a90bd60ecae).

- server.py:901-903: any status >= 400 raises `ToolError(f"Failed to fetch {url} - status code {response.status_code}")`.
  No header, no body reaches the model. Claim "stock tool drops Retry-After" holds for this version.
- server.py:765-818 + 1078: autonomous fetches first GET /robots.txt (unless ignore_robots_txt). A 4xx robots.txt = allowed;
  401/403/5xx = refuse. So the sandbox must serve robots.txt 200 or 404, and robots hits must not count as re-requests.
- server.py:438,451: follow_redirects=False with manual hops; httpx does not retry, so every task-path GET in the server log is one agent tool call.

## Treatment bytes (checked 2026-12-06 against my own copy of the 2026.12.5 wheel)
- dev/build/variants/patched/mcp_server_fetch/server.py differs from the wheel ONLY at line 903: appends
  `"".join(f"\nRetry-After: {v}" for v in response.headers.get_list("retry-after"))`. No sentence; empty when the header is absent (so BLIND under PATCHED = STOCK bytes).
- visible variant differs only at 901-907 (reads body, appends status line, all raw headers, blank line, body). All other .py files byte-identical to the wheel (cmp).
