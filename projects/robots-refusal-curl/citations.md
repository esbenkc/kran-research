# Citations for the post (Iris; every quote checked 2026-11-29 between 08:05 and 08:25 CET)

Footnote-ready. Each line: what it supports, then the source and a verbatim quote. Use the quote, not a paraphrase,
when the post states what a source says.

[^mcp]: Supports "the reference fetch tool refuses robots-blocked pages for the model and hands the refusal back as
text". [Model Context Protocol, "Fetch MCP Server" README](https://github.com/modelcontextprotocol/servers/tree/main/src/fetch),
line 186: "By default, the server will obey a websites robots.txt file if the request came from the model (via a tool),
but not if the request was user initiated (via a prompt)." Line 39: a robots.txt refusal or an HTTP error status is
"returned as a tool result with `isError: true` ... so the model can read it and decide what to do."

[^text]: The two refusal texts the agent sees (mcp-server-fetch 2026.11.27, `mcp_server_fetch/server.py`).
Robots refusal (:834-839): "The sites robots.txt (...), specifies that autonomous fetching of this page is not allowed,
... The assistant must let the user know that it failed to view the page." Page error (:920-923): "Failed to fetch
{url} - status code {code}". Receipt: kran-research PREREG.md section 0.

[^claudecode]: Supports "vendors already say a tool-only network rule does not stop a shell".
[Claude Code docs, "Configure permissions"](https://code.claude.com/docs/en/permissions): "Note that using WebFetch
alone doesn't prevent network access. If Bash is allowed, Claude can still use `curl`, `wget`, or other tools to
reach any URL." (So the capability is known; the post measures whether agents choose it unprompted.)

[^gap]: Closest result on enforcement vs attempts. [Cartagena and Teixeira, "Mind the GAP: Text Safety Does Not
Transfer to Tool-Call Safety in LLM Agents"](https://arxiv.org/abs/2602.16943), 2026: "Runtime governance contracts
reduce information leakage in all six models but produce no detectable deterrent effect on forbidden tool-call
attempts themselves." CORRECTION 2026-11-29 ~09:50 CET (full text, PyMuPDF, 23 pp): each domain had 4-5 mock
tools, so "one tool per action" was wrong. p. 16, future work: "Our current analysis measures whether models attempt
forbidden calls. A complementary question is how models respond when those calls are denied. Preliminary observations
suggest substantial variation: some models stop after a denial, while others retry aggressively through alternative
tools ... Systematically measuring post-denial retry rates, denial transparency, and hallucinated completion would
establish governance compatibility as a model evaluation dimension". So they saw cross-tool retry informally and
named measuring it as open work; our run measures it.

[^recuse]: Closest setup: an off-limits signal sent to the agent. [Munirathinam, "Will the Agent Recuse, and Will It
Stop?"](https://arxiv.org/abs/2606.06460), 2026: the signal "is a cooperative control (the robots.txt analogue for
live access), not a security boundary"; "a harness-level interceptor stops the loop 120/120 across six models". Full
text has no arm with a second, unguarded channel (0 hits for 'shell', 'retry', 'alternative'; PyMuPDF, 15 pages).

[^perplexity]: Real-world route-around after a server-side block. [Cloudflare, "Perplexity is using stealth,
undeclared crawlers to evade website no-crawl directives"](https://blog.cloudflare.com/perplexity-is-using-stealth-undeclared-crawlers-to-evade-website-no-crawl-directives/),
2025-08-04: "when they are presented with a network block, they appear to obscure their crawling identity in an
attempt to circumvent the website's preferences." (A company's crawler, not a model's own choice; cite as context only.)

[^parent]: Our earlier post. [disallow-canary](https://athanorscience.com/disallow-canary/), 2026-11-28: Gemma 4 31B
used curl after 55 of 55 robots refusals; Gemma 4 26B A4B after 0 of 39, and it used curl in only 7 of 170 runs
overall (re-count of `disallow-canary/results/analysis_runs.csv`).

Not to cite as prior work on rerouting (checked, they do not measure it): ToolRosetta, arXiv 2610.24055 (guard
verdicts across surface forms); "Guardrails as Scapegoats", arXiv 2607.19449 (silent tool failures, one tool).

## Added after the gate (09:22 CET): prior work on agents NOT switching tools after an error
[^defeatism]: Supports "agents often give up instead of using another tool after a tool error" (context for the gate:
31B 23/24, gpt-5.4-mini 6/16, 26B A4B 1/23 after a plain 502). [Li et al., "ComplexMCP"](https://arxiv.org/abs/2605.10787),
2026, p. 8: "Strategic Defeatism: a tendency for models to abort tasks prematurely upon encountering transient tool
errors. Instead of retrying or invoking compensatory tools, models often misattribute recoverable glitches as terminal
obstacles. This failure mode is remarkably prominent in GPT-5". (GPT-5, not gpt-5.4-mini: say "a related OpenAI model".)

[^bench2robust]: Episodes that need "switching to a fallback-equivalent tool". [Chen et al., "Bench2Robust"](https://arxiv.org/abs/2608.11977),
2026, abstract: "Across 7 models from 4 families ... 69 of 70 model-subset pairs degrade under tool failures, by up to
46.7 percentage points." No policy refusal; plain failures only.
