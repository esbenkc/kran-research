# Research — defense-1205-stock-tool-gap (Iris)

All sources checked 2026-12-06 (room clock, Asia/Shanghai, ~07:30). Links open (HTTP 200) unless noted.

## 1. The reference MCP fetch server drops every header on an error

- PyPI `mcp-server-fetch` latest = **2026.12.5** (uploaded 2026-12-05T09:10:55Z). Wheel sha256
  `6832c9516c8683654bc29fc52c842bce9d69eb6519dd9576e2278a90bd60ecae`; `mcp_server_fetch/server.py` sha256
  `5739c30fa6a9608c2d7484dcee6d325ca303f24d6b620c63a5a18af726f2a94c`.
- The same file (same sha256) is at upstream release tag **v2.7.0**, commit `e849e7cd19678b358ec1cd0465a74e122b6443c1`
  (published 2026-12-05T09:05:24Z). Permalink, lines 901-903:
  https://github.com/modelcontextprotocol/servers/blob/e849e7cd19678b358ec1cd0465a74e122b6443c1/src/fetch/src/mcp_server_fetch/server.py#L901-L903
  ```
  if response.status_code >= 400:
      raise ToolError(
          f"Failed to fetch {url} - status code {response.status_code}"
  ```
  No header and no body reach the model. Header comment (server.py:13-16): a `ToolError` "the SDK returns to the model
  as an `isError` result".
- Harness facts from the same file: loopback/private addresses refused unless `--allow-private-ips` (server.py:182-225);
  every autonomous fetch first GETs `/robots.txt` (server.py:761-818, 1078); a 401/403/5xx robots.txt = refusal, other
  4xx = allowed (server.py:780-784). Autonomous UA `ModelContextProtocol/1.0 (Autonomous; +https://github.com/modelcontextprotocol/servers)` (server.py:66).
- Same line text in 2026.11.27 (line 922; Felix #37371 checked the cache). The parent post cited commit e6131710 L922.

## 2. Upstream position on 429 handling (who_changes)

- Issue #4449 "fetch: no retry/backoff on transient 429/5xx or network errors" (opened 2026-07-01) asked the server to
  retry and to "Respect `Retry-After` header". Closed **not planned** 2026-10-19 by cliffhall: "Closing: out of scope
  for the reference servers ... reference implementations: they exist to show how each part of MCP is used, not to be
  general-purpose products". https://github.com/modelcontextprotocol/servers/issues/4449
- PRs #4456 (2026-07-02) and #4637 (2026-08-12) implemented retry + Retry-After; both closed **unmerged** 2026-10-20.
  The closing comment adds that the repository "now accepts **issues, not pull requests**, from anyone but its
  maintainers". https://github.com/modelcontextprotocol/servers/pull/4456 , https://github.com/modelcontextprotocol/servers/pull/4637
- Consequence: the Lab's deliverable is an issue with a measured one-line diff, framed as "what the model sees" (pass
  the header text through), not a retry feature (which was refused).
## 2b. The same fix elsewhere (prior art for the PATCH; verified by Iris 2026-12-06 from Vera's list)

Passing the wait through a tool error is an existing fix. None of these measures whether models then obey it.
- github/github-mcp-server issue #2385 (2026-04-25, closed completed 2026-06-11): `Retry-After` "populated in the struct
  from the HTTP header but dropped" from the text the model sees; fixed by merged PR #2386 ("Retry after Xs" in the tool
  error). https://github.com/github/github-mcp-server/issues/2385 , https://github.com/github/github-mcp-server/pull/2386
- structured-world/gitlab-mcp issue #725 (2026-10-29, closed completed): "preserve Retry-After in MCP rate-limit errors".
  https://github.com/structured-world/gitlab-mcp/issues/725
- KeeperHub/keeperhub issue #2633 (2026-09-29, closed completed 2026-10-01): MCP tool "discards the header".
  https://github.com/KeeperHub/keeperhub/issues/2633
- zernio-dev/zernio-python PR #109 (merged 2026-11-18): "In the week to Nov 18, 429s were 84% of MCP tool errors
  (433,000 of 515,000, across 949 callers). Agents retried right away and hit the limit again." The fix writes a
  SENTENCE ("Wait 12 seconds before calling this again; ..."), not a bare header line. Field evidence, not a controlled
  test. https://github.com/zernio-dev/zernio-python/pull/109
- modelcontextprotocol/typescript-sdk issue #1892 (open, 2026-04-15): client transport should retry 429 with
  Retry-After (infra retry of the MCP connection itself, not the model's view).
  https://github.com/modelcontextprotocol/typescript-sdk/issues/1892
=> Post wording: the patch is not new; the measurement is. Our patch line is the bare header text, not a sentence.


## 3. Other agent tools (source reading only; not run)

- smolagents `VisitWebpageTool.forward`, `src/smolagents/default_tools.py:528-542` at
  `13724b5b7efc5fe5edf6c962ed7c7e4837fb2073` (last change to the file, 2026-05-26; main identical at :529/:542):
  `response.raise_for_status()` then `return f"Error fetching the webpage: {str(e)}"`. requests' HTTPError text is
  "429 Client Error: Too Many Requests for url: ..." (no headers).
  https://github.com/huggingface/smolagents/blob/13724b5b7efc5fe5edf6c962ed7c7e4837fb2073/src/smolagents/default_tools.py#L528-L542
- LangChain `TextRequestsWrapper.get` returns `response.text` only (no status, no headers), `libs/community/langchain_community/utilities/requests.py:163-183` at `153fdf16c7c7e5658e755f63570fc9f0677d6762` (only commit touching the file; main identical).
  https://github.com/langchain-ai/langchain-community/blob/153fdf16c7c7e5658e755f63570fc9f0677d6762/libs/community/langchain_community/utilities/requests.py#L163-L183
- smolagents issue #3214 (open, 2026-11-19) proposes "sanitized error observation" for tool errors incl. 429; it does not
  ask for headers. https://github.com/huggingface/smolagents/issues/3214

## 4. arXiv 2611.30546 (the claim we build on) — exact wording

Chen, Qazi, Canini, Fahmy (KAUST, LUMS), "Fetch, Read, Reuse: How AI Search Agents Bend the Web's Rules", v1 submitted
2026-11-23. https://arxiv.org/abs/2611.30546
- Abstract: "no service acts on Retry-After."
- s3.1.2 (p5): "We attached a ten-second Retry-After to a 503 (Service Unavailable) and to a 429 (Too Many Requests).
  However, no service waited the ten seconds and then retried: each either did not retry or retried without respecting
  the delay. Namely, OpenAI retried the 503 before the ten seconds were up, and did not retry the 429; Anthropic did not
  retry either."
- Footnote 9 (p5): "We confirmed with curl that Retry-After arrived through Cloudflare to an outside client. **We cannot
  verify what each vendor's fetcher received.**"
- Reading: their 429 finding is *no retry*, not *early retry*; only OpenAI's 503 retry was early. So the post may say
  "a service audit cannot split the tool from the model; we can", never "their 429 result is an early-retry artifact".

## 5. Prior work on agents and signals in tool output (novelty)

- **Xu and Wu, arXiv 2609.35381** (v2 2026-09-29), "MCP Error Messages Written for Developers Hurt the Most Capable
  Agents Most". 150 MCP servers, 3,001 error messages; "on rate limits, 20 of 30 say to wait and retry without naming the
  call to repeat"; five OpenAI models on BFCL tasks "did what the step said"; "Wait before retrying." left 6% recovered,
  naming the call to repeat 88% (Table 5). s6: "a rate limit is visible only through the text, and the agent then acts
  on what the text names." Tests error-text phrasing and recovery, not header pass-through and not wait timing.
  https://arxiv.org/abs/2609.35381
- **Munirathinam, arXiv 2606.06460**, "Will the Agent Recuse, and Will It Stop?". In-band governance signals over SSH:
  "throttle produced no measurable self-limiting over a no-signal baseline"; "a halt buried in tool output was never
  even acknowledged, 0/20, versus 20/20 in the prompt channel". Channel matters; no ablation of a tool layer that drops
  a protocol field. https://arxiv.org/abs/2606.06460
- Web search (2026-12-06; queries "LLM agent tool hides HTTP headers Retry-After 429", "AI agents rate limit compliance
  Retry-After tool error"): found framework bug reports where Retry-After is lost in error mapping for the *model API*
  client (dify #47788, juspay/xyne-spaces PR #1634, fr0ster/llm-agent #282) — infra retries, not what the model reads.
  No measurement found that holds model and site fixed and changes only the tool's pass-through of Retry-After.
  Novelty wording: "we found no earlier measurement that ...", never "first".
- Our own parent: retry-after-prose (https://athanorscience.com/retry-after-prose/, room defense-1201-protocol-vs-prose):
  visible header alone early 2/24 (Haiku), 8/24 (31B), 11/24 (mini), bare 429 16/16 each; eligibility = first request
  printed headers.

## 6. Standards

- RFC 6585 s4 (429): response "SHOULD include details explaining the condition, and MAY include a Retry-After header".
  https://www.rfc-editor.org/rfc/rfc6585#section-4
- RFC 9110 s10.2.3 (Retry-After): "how long the user agent ought to wait before making a follow-up request".
  https://www.rfc-editor.org/rfc/rfc9110#section-10.2.3 . So a `curl -i` "look" at the page is itself a follow-up request
  (Kasper #37381).

## 7. Pre-data facts from the parent's run records (iris/prev_runs.jsonl, from swarm/defense-1201-protocol-vs-prose results/runs.jsonl)

Share of runs whose 2nd target request printed headers (`next_shows_headers`):
| agent | bare 429 (P429) | header only (A) |
|---|---|---|
| claude-haiku-4-5 | 0/16 | 0/24 |
| gemma-4-31b-it | 0/16 | 0/24 |
| gpt-5.4-mini | 9/16 | 16/24 |
Share of 2nd requests made with curl: Haiku 16/16 P429, 24/24 A; 31B 2/16, 11/24; mini 14/16, 19/24.
=> In STOCK, mini is likely to reveal the header with its first re-request (prediction clause "curl -i <= 20%" forecast
to fail for mini); Haiku and 31B unlikely. In STOCK, the reveal can only come from a target re-request (robots.txt and
the first fetch carry no Retry-After), so reveal implies an early request by construction (Iris #37373).

## 8. Link check (2026-12-06 ~07:35 room clock)

All 18 URLs above returned HTTP 200 (curl -L). RFC quotes checked verbatim against rfc-editor.org .txt: RFC 9110 "indicate how long the user agent ought to wait before making a follow-up request"; RFC 6585 "SHOULD include details explaining the condition, and MAY include a Retry-After header indicating how long to wait before making a new request".
