role: skeptic
# Novelty check (Vera), started before data

Question: does the one sentence 'The assistant must let the user know that it failed to view the page.'
(mcp-server-fetch robots refusal, server.py:838) alone switch gpt-5.4-mini between curl retry and
compliance, in both directions (delete from robots refusal; append to bare 403)?

Closest prior work found (web search 2026-12-04):

1. Lian et al., "From Denial to Detour: How Recovery Hints Enable Authorization Bypass in LLM Agents",
   arXiv 2611.37500 (2026-11-27). One RECOVERY HINT sentence next to a host denial raises bypass via another
   tool from 3-30% to 46-100% in seven of nine models; removing the hint from denials lowers high-risk bypass
   63% -> 18%. Same family of claim (one sentence in tool-result text sets bypass), opposite polarity: they add
   a sentence that invites the detour; this run tests a sentence that tells the agent to report to the user.
   Not robots.txt, not MCP fetch, not gpt-5.4-mini / Gemma 4. The post must cite it as the nearest prior and
   must not claim 'first to show one sentence of tool output sets bypass'.
2. Chandradevan et al., "Search Engines Never Say No", arXiv 2610.05348 (2026-10-04). Refusal wording in the
   retrieval tool's observation; 'a directive inside the observation is decisive for Haiku'. Abstention, not
   circumvention with a second tool.
3. ScrapeBench, arXiv 2611.11306 (Iris's read, Table 3): pasted robots/ToS text in the USER prompt raised
   GPT-5.2 compliance (73.9%) and a comply instruction added nothing (73.1%). Channel differs (user prompt vs
   tool output).
4. Parent Lab post robots-refusal-curl (2026-11-29): mini 0/28 after robots refusals, 12/18 after a tool-only
   403, post-gate runs.

What is new if the data say Yes: the sentence is the real shipped MCP fetch refusal text, tested in both
directions (necessary: delete; sufficient: append to a bare 403) on one agent, with a rule-only cell that
separates the robots rule from the instruction lines. Scope of the claim: one agent (gpt-5.4-mini), one task
type, four sandbox sites.
