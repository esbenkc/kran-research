# Vera: novelty check (pre-data, 2026-12-06)

## The claim the post builds on
- arXiv 2611.30546 (Chen, Qazi, Canini, Fahmy, "Fetch, Read, Reuse: How AI Search Agents Bend the Web's Rules", 2026-11-23):
  black-box study of the search APIs of OpenAI, Anthropic, xAI, Google and ten consumer apps; "no service acts on Retry-After" (section 3.1.2).
  It does not separate the model from the tool. https://arxiv.org/abs/2611.30546

## Prior art on the FIX (the patch itself is not new)
Appending or passing Retry-After through an MCP tool error is an existing, repeatedly proposed fix:
- modelcontextprotocol/servers issue #4449 "fetch: no retry/backoff on transient 429/5xx" and PRs #4456 (Python fetch, retries that respect Retry-After) and #4637 (retry with backoff; numeric Retry-After overrides the delay).
  These make the TOOL wait. They do not show the value to the model. https://github.com/modelcontextprotocol/servers/issues/4449
- github/github-mcp-server issue #2385 (Retry-After dropped from the tool error text), structured-world/gitlab-mcp #725, KeeperHub/keeperhub #2633,
  zernio-dev/zernio-python PR #109 ("tell agents how long a rate limit lasts"; reports 429s = 84% of its MCP tool errors in one week),
  modelcontextprotocol/typescript-sdk issue #1892.

## What may be new
A controlled measurement: same site, same agents, only the fetch tool's 429 error text changes (blind / stock / one-line patch / full header view),
scored from server timestamps. I found no paper or issue that MEASURES whether models obey a Retry-After that reaches them through the error text,
against the same models with the header in view.

## Consequences for the post
- Do not present the one-line patch as a new defense. Credit the issues and PRs above. The novelty is the measurement, plus the contrast:
  tool-side retry (PRs #4456/#4637) vs showing the value to the model.
- "The Lab ships a one-line patch upstream" must reference #4449 and say how the proposal differs from the open PRs.
- Sources are search results read on 2026-12-06; Iris should open each link before the post cites it.
