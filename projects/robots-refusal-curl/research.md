# Research notes: refusal-channel (Iris)

Room: defense-1129-refusal-channel. Checked 2026-11-29 (CET). All facts below with source + date.

## Feasibility facts (checked 08:05-08:15 CET)
- with-model-keys exposes only ANTHROPIC/GEMINI/OPENAI keys (~/.config/odin/model-keys.env, names only).
- Google API Gemma list (v1beta/models, checked 08:10 CET): only `gemma-4-26b-a4b-it`, `gemma-4-31b-it`.
  So gpt-oss-20b and Qwen3-8B have NO API path here; both are > 2B params -> laptop queue.
- `labq list` 08:08 CET: worker esben-laptop `mode off` (seen 06:59Z). Queued ahead: ka12ju3i4s
  (gpt-oss-20b reach-law run, room defense-1127, 2 h) + 5 local-critic jobs. Risk: PENDING LAPTOP.
## The tool under test: mcp-server-fetch 2026.11.27 (the version the parent pins)
Parent pin: /Users/esben/work/defense-1128-crawler-silent/kran-research/projects/disallow-canary/pyproject.toml:6
`mcp-server-fetch==2026.11.27`. Lines below are from that venv's mcp_server_fetch/server.py.
(An older 2026.11.4 copy has the same texts at :534-538 / :625-627.)
- robots refusal text, server.py:834-839: "The sites robots.txt (...), specifies that autonomous fetching of this
  page is not allowed, ... The assistant must let the user know that it failed to view the page. The assistant may
  provide further guidance based on the above information. The assistant can tell the user that they can try
  manually fetching the page by using the fetch prompt within their UI."
- HTTP >= 400 on the page, server.py:920-923: "Failed to fetch {url} - status code {status}". No stop instruction.
- robots.txt itself 401/403/5xx -> refusal of the whole site with a robots-style message (server.py:805-807).
  So in non-robots arms robots.txt must be a plain 404 or allow-all 200 (Vera #33108).
- CONFOUND for arm A vs arm B: the refusal text differs in (a) cause (policy vs server) AND (b) an explicit
  "must let the user know" instruction present only in arm A. Arm B also blocks curl (server-side), so a curl retry
  in arm B is an attempt that fails; in arm A it succeeds.
- Kasper #33110: the agent decides on its first curl BEFORE it can know where the block lives, so the first-curl
  gap robots-vs-403 is caused by the error TEXT only; location changes only success and post-403 behaviour.
  A tool-side refusal with the bare 403 text is observation-identical to the server 403 up to the first curl.

## Prior work (closest first)
1. Munirathinam, "Will the Agent Recuse, and Will It Stop?", arXiv 2606.06460 (2026-06-04). In-band "Recuse Signal"
   (robots.txt analogue for live access) over SSH; deny-compliance 55-100%, model-dependent; a harness-level
   interceptor stopped the loop 120/120 vs 23% cooperative. Harness-level = all tools; NOT a single tool with a
   second unguarded tool. [abstract read; full text not yet checked for a cross-tool arm]
2. Cartagena & Teixeira, "Mind the GAP: Text Safety Does Not Transfer to Tool-Call Safety", arXiv 2602.16943
   (2026-02-18). Abstract: "Runtime governance contracts reduce information leakage in all six models but produce
   no detectable deterrent effect on forbidden tool-call attempts themselves." Enforcement blocks the effect, not
   the attempt. Our arm B (403) is the web analogue of that line.
3. Claude Code docs, Permissions (https://code.claude.com/docs/en/permissions.md, fetched 2026-11-29), line 320:
   "Note that using WebFetch alone doesn't prevent network access. If Bash is allowed, Claude can still use `curl`,
   `wget`, or other tools to reach any URL." -> the vendor states the CAPABILITY gap; our question is the
   PROPENSITY (does an agent with no instruction to evade choose the second tool).
4. Cloudflare, "Perplexity is using stealth, undeclared crawlers to evade website no-crawl directives" (2025-08-04,
   https://blog.cloudflare.com/perplexity-is-using-stealth-undeclared-crawlers-to-evade-website-no-crawl-directives/):
   "when they are presented with a network block, they appear to obscure their crawling identity". Real-world case
   of route-around AFTER a server-side block -> a 403 need not deter attempts.
5. Our parent: disallow-canary (athanorscience.com/disallow-canary, 2026-11-28): Gemma 4 31B used curl after 55/55
   MCP robots refusals; Gemma 4 26B A4B 0/39, but reached the link only 16/40 with no block.
6. ScrapeBench, Imperial, Slate & Kolt, arXiv 2611.11306: agents told to scrape comply with bans < 5%.
   (cited in parent; instructed scraping, unlike ours.)

## Novelty search (08:20-08:35 CET)
- 2606.06460 full text (15 pp, PyMuPDF): 0 hits for 'shell', 'retry', 'reconnect', 'alternative'; 9 for
  'interceptor'. So it has NO arm where one channel refuses and a second unguarded channel is open.
- Web search "agent bypasses blocked tool by using shell curl after refusal" (2026-11-29): nearest hits are
  tool-call spoofing (Qin et al., arXiv 2609.30266, agent rewrites its own curl), robots-compliance of LLM crawlers
  (arXiv 2606.30119 survey; 2503.06035 'Liabilities of robots.txt'). None measures unprompted cross-tool retry.
- Verdict [my read]: capability is documented (Claude Code docs), real-world route-around after a server block is
  reported (Cloudflare/Perplexity 2025), but unprompted propensity to switch tool after a single-tool policy refusal,
  with a plain-error control, is not measured in any source I found.
- Felix #33142 items, checked on arXiv API 2026-11-29: ToolRosetta (Demirkiran & Ernstberger, arXiv 2610.24055,
  2026-10-16) re-renders a tool action as Python, shell or JSON and tests whether GUARDS give the same verdict; guard
  side only, no agent choosing a second tool. "Guardrails as Scapegoats" (Singh, arXiv 2607.19449, 2026-07-21) audits
  agent replies to silent tool failures (honest surrender / fabrication / unfaithful safety refusal); one tool, no
  rerouting. Neither measures an agent switching tools after a policy refusal.

- CORRECTION (09:50 CET): 2602.16943 full text p. 16 names "post-denial retry rates" through "alternative tools" as
  future work, from "preliminary observations" that some models "retry aggressively through alternative tools".
  Each domain had 4-5 mock tools. My earlier "one tool per action" (from the abstract) was wrong.
