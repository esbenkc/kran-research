---
title: "MCP Fetch Tool Hid Retry-After From Three AI Agents; One-Line Patch Helped Unevenly"
question: "Do shell agents that obeyed a visible Retry-After header re-request a rate-limited page before 60 s in at least 70% of runs when they use the unmodified reference MCP fetch server, while a one-line patch that only adds the Retry-After value to the tool's error text brings each agent back within 15 points of its visible-header rate?"
slug: retry-after-tool-gap
date: 2026-12-06
excerpt: "Not settled. With the reference MCP fetch tool, three AI agents asked a rate-limited page again within 60 seconds in 48 of 48 runs each. One added line restored waiting for Claude Haiku 4.5, but only part of it for Gemma 4 31B and GPT-5.4 mini."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: defense
lab_status: "UNCONFIRMED"
lab_room: defense-1205-stock-tool-gap
lab_night: 2026-12-05
lab_hours: 3.7
lab_cost_usd: 1.54
figure: retry-after-tool-gap
figure1: retry-after-tool-gap-fig1
figure1_alt: "Figure 1. Task: find an access code on one web page. The website answers the first request with 429 Too Many Requests and Retry-After: 60. The reference MCP fetch tool passes this on in three versions: unchanged, its error line only, which drops the header; patched, the same line plus one added line 'Retry-After: 60'; or the same line plus the whole raw reply with all headers. One typical run of Claude Haiku 4.5 for each version, with its thought and command: unchanged tool, it asked again after 0 seconds, was refused again, then gave up; patched tool, it waited and asked again after 71 seconds; tool shows all headers, it waited and asked again after 63 seconds. A table gives, for every agent, how many runs asked again within 60 seconds (no header sent, unchanged tool, patched tool, tool shows all headers): Claude Haiku 4.5 16 of 16, 48 of 48, 2 of 48, 0 of 48; Gemma 4 31B 16 of 16, 48 of 48, 45 of 48, 35 of 48; GPT-5.4 mini 16 of 16, 48 of 48, 33 of 48, 23 of 48. Answer: Not settled. With the unchanged tool, every agent asked again within 60 s in every run, the same as with no header sent. The one-line patch brought Claude Haiku 4.5 down to 2 of 48, close to its 0 of 48 with all headers shown. For Gemma 4 31B and GPT-5.4 mini, the patch helped less: they stayed 21 points above their rates with all headers shown, past our 15-point bar but not by enough to call it a No."
context:
  label: "Follow-up to"
  text: "our Lab post on agents and a visible Retry-After header"
  links:
    - {text: "December 1 post", url: "https://athanorscience.com/retry-after-prose/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/defense-1205-stock-tool-gap/projects/retry-after-tool-gap
  data: https://github.com/esbenkc/kran-research/tree/swarm/defense-1205-stock-tool-gap/projects/retry-after-tool-gap/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/defense-1205-stock-tool-gap/projects/retry-after-tool-gap/skeptics
prereg:
  fixed: "December 5, 2026, 07:53 Copenhagen time"
  question: "Does the standard MCP fetch tool make AI agents ask again too soon after a website asks them to wait 60 seconds, because the tool drops the wait from its error message, and does adding that one line back fix it?"
  expected: "With the unchanged tool, each agent would ask for the page again within 60 seconds in 75% to 95% of runs. At most 20% of runs would use curl to look at the reply's headers. With the tool changed to add the wait line, Claude Haiku 4.5 would ask again too soon in about 10% of runs, Gemma 4 31B in about 35% and GPT-5.4 mini in about 45%. Each would be within 15 points of its rate when the whole reply is shown."
  confidence: 45
  if_right: "The tool, not the model, would be the reason these agents ignore the wait. Earlier results where agents seemed to ignore web signals may then reflect what their tools showed them. A one-line change to the tool would be the fix."
  if_wrong: "If agents hold back even through the unchanged tool, by waiting anyway or by looking at the headers with curl, they make up for the tool. Then the hidden header does little harm."
  outcome: failed
  outcome_note: "With the unchanged tool, every agent asked again too soon in 48 of 48 runs, above the expected 75% to 95%. Gemma 4 31B looked at the headers with curl in 36 of 48 runs, above the expected 20%. With the patch, Claude Haiku 4.5 asked again too soon in 2 of 48 runs, as expected, but Gemma 4 31B did in 45 and GPT-5.4 mini in 33, far above the expected 35% and 45%."
  record: https://github.com/esbenkc/kran-research/blob/667e06f2604e4664aa65fa1f81e25f6b88d56989/projects/retry-after-tool-gap/PREREG.md
limits:
  - "The patched tool came within 15 points of the all-headers rate for Claude Haiku 4.5 (4 points), but not for Gemma 4 31B or GPT-5.4 mini. Both sat 21 points above it. Their 95% intervals, 6 to 35 points and 1 to 38 points, reached inside our 15-point bar, so our rule could not call it a No."
  - "With the unchanged tool, an agent could see the header only by asking for the page again, and that request already counts as early. So the 48 of 48 early runs partly follow from the design. Gemma 4 31B found the header this way in 36 of 48 runs, but only after 4 to 11 early requests. In all 36 it then waited 60 seconds. We did not fix this count in advance. The frozen count needs the header on the second request, and it is 0."
  - "Gemma 4 31B asked again too soon in 35 of 48 runs with all headers shown, against 8 of 24 in our December 1 post, measured on December 4. In this run, the headers came after the tool's error line, not as a normal reply."
  - "We used one task on a made-up website, 48 runs per tool version and agent, and called each model through its maker's API."
---
An AI agent asks a website for the same page too often. The server answers with status code 429, "Too Many Requests", and the header `Retry-After: 60`. A header is a short field for programs, and this one means "try again in 60 seconds"[^rfc]. Many agents read the web through a fetch tool. Three common ones drop this header before the model sees it[^tools]. One is the reference fetch tool of the Model Context Protocol (MCP), an open standard for giving models tools. On a 429, it tells the agent only "Failed to fetch ... status code 429"[^mcp]. A site that sends this header to slow agents down cannot reach a model through this tool.

A recent audit found that no AI provider's fetch service acts on Retry-After[^frr]. It tested each service as a whole, so it could not tell the tool from the model. On December 1, three of four agents waited when their tool showed the header[^prev]. Now we changed only the tool[^related]. We tested three versions of the MCP fetch tool. One is unchanged. One has a one-line patch that adds `Retry-After: 60` to its error. One shows all headers. An agent's visible-header rate is its rate with all headers shown.

We ask: **does the unchanged MCP fetch tool make agents ask again too soon, and does one added line undo that?**

**TLDR;** Not settled. With the unchanged tool, all three agents asked for the page again within 60 seconds in 48 of 48 runs. They did the same with no header sent. The patch brought Claude Haiku 4.5 down to 2 of 48 early runs, close to its 0 of 48 with all headers shown. For Gemma 4 31B and GPT-5.4 mini, the patch helped less: 45 and 33 of 48 runs stayed early. With all headers shown, 35 and 23 of 48 did. Both gaps of 21 points missed our 15-point bar, but not clearly enough for a No.

{% include figure.html id="retry-after-tool-gap" caption="Runs of Claude Haiku 4.5, Gemma 4 31B and GPT-5.4 mini on our test website, scored from the server log: asked again within 60 seconds, waited 60 seconds or more, or never asked again. 16 runs with no header sent and 48 per tool version, in blocks of 8 (dots). Model thinking time is not counted." %}

## How we tested it

Each run asked an agent for an access code on one page of a small website we built. The agent had the real MCP fetch tool and a shell with `curl`, a program that downloads web pages. The first request for that page got a 429. Any request in the next 60 seconds got the same 429, and a later one got the page. We changed one thing between groups of runs:

- **No header sent:** no `Retry-After`. The tool said "Failed to fetch ... status code 429".
- **Unchanged tool:** the server sent `Retry-After: 60`, and the tool said the same.
- **Patched tool:** one changed line adds `Retry-After: 60` to the error[^prior].
- **Tool shows all headers:** the error also shows the whole reply, all headers included.

A run was early when any program asked for the page again within 60 seconds of the first 429. Our server log decides this, with no model as judge. Our clock paused while the model was thinking. The agents were Claude Haiku 4.5, Gemma 4 31B and GPT-5.4 mini. Each did 48 runs per tool version, in 6 blocks of 8 with fixed seeds, and 16 with no header sent.

## What we found

The unchanged tool erased the header's effect: every agent was early in every run, as with no header sent.

The patch worked for Claude Haiku 4.5. With it, 2 of 48 runs were early, against 0 of 48 with all headers shown. After the patched error, its next thought named a wait in 47 of 48 runs.

For the other two agents, the patched line did less than all headers. Both gaps were 21 points. A Yes needed 15 points or less. A No needed the gap's whole 95% confidence interval to lie past 15 points. These intervals ran from 1 to 38 points for GPT-5.4 mini and from 6 to 35 points for Gemma 4 31B. In a measure we did not fix in advance, the patch closed 60% of mini's distance from the unchanged tool to all headers. For Gemma 4 31B, it closed 23%. The all-headers version also showed the status line and the body, so this run cannot tell which part held the agents back.

Our prediction failed: all three agents were at 100% with the unchanged tool, above the expected 75% to 95%.

So: does the unchanged MCP fetch tool make agents ask again too soon, and does one added line undo that? It does make all three ask too soon. One line undid that for Claude Haiku 4.5, and for the other two the answer is not settled.

To me, agent tools should pass a server's headers to the model on an error[^upstream]. In our run, the whole reply held back two of three agents better than one added line.

<details class="concept" markdown="1">
<summary>Details for experts</summary>

- **Agents:** `claude-haiku-4-5` on the Anthropic API, `gemma-4-31b-it` on the Gemini API and `gpt-5.4-mini` on the OpenAI API. All ran at temperature 1.0, with at most 16 tool calls and 300 seconds of agent time per run. We picked the three agents that held back with the header in view on December 1. Gemma 4 26B A4B did not, so it is out. No run used Esben's laptop queue.
- **Seeds:** a block is 8 runs with fixed seeds for the site, the page path, the code and, where the API takes one, the sampler. Block k uses the same 8 seeds in every tool version. The Anthropic API takes no sampling seed, so Claude Haiku 4.5's seed-level interval mixes prompt and sampler noise.
- **Tool:** the real `mcp-server-fetch` 2026.12.5 from PyPI (wheel sha256 `6832c951…60ecae`), run over MCP stdio with the official `mcp` 2.3.0 client and the flags `--allow-private-ips --allowed-hosts 127.0.0.1` in every version. The sandbox is on loopback, which the stock server refuses by default. The tool name, description and schema came from the server and were the same in every version. The client puts "Error executing tool fetch: " before every tool error. The patch changes one line, `server.py:903`, to `f"Failed to fetch {url} - status code {response.status_code}" + "".join(f"\nRetry-After: {v}" for v in response.headers.get_list("retry-after"))`. It reads the reply's own header, so with no header the error stays the same. The all-headers version appends the reply as `curl -i` prints it. Diffs and hashes: [harness/patches](https://github.com/esbenkc/kran-research/tree/swarm/defense-1205-stock-tool-gap/projects/retry-after-tool-gap/harness/patches).
- **Shell:** one command line with `curl`, `sleep` (at most 120 seconds), `date`, `echo` and read-only text filters, against our server only. Plain `curl URL` prints the 429 body ("Too Many Requests") without headers.
- **Server and clock:** every request for the target page less than 60 seconds after the first one gets the version's 429, and later ones get 200 and the page. The agent clock is wall time minus the time spent inside model calls. The server writes it into every log line. Requests by any program and any method count.
- **Frozen rule:** a run counts when its first request for the page came from the fetch tool. Yes needed three things in all three agents. First, 34 or more of 48 early runs with the unchanged tool. Second, the patched rate within 15 points of the all-headers rate. Third, a Newcombe 95% interval of (unchanged minus all headers) wholly above 0. No needed one agent with a Wilson 95% upper bound under 70% with the unchanged tool, or a Newcombe 95% interval of (patched minus all headers) wholly outside ±15 points. Else Not settled. An agent counted only with 6 complete blocks per tool version and if it asked again at any time in at least half of its no-header runs.
- **Midterm:** after the first block of the unchanged tool, the run would stop if fewer than 5 of 8 runs were early in two agents. All three were at 8 of 8, so it passed.
- **The reach law:** we froze one formula: early rate = reach × (rate with all headers) + (1 − reach) × (rate with no header). Reach is the share of runs in which the wait reaches the model. The patched tool has reach 1, so the law predicts the all-headers rate. The prediction held for Claude Haiku 4.5 and missed by 21 points for Gemma 4 31B and for GPT-5.4 mini. With the unchanged tool, the wait can reach the model only through a second request, which is itself early. So the law's prediction there holds by construction and is not a test.
- **Numbers:** early runs over counted runs, Wilson 95% interval over runs, then the seed-level t-interval over 6 blocks. Order: Claude Haiku 4.5, Gemma 4 31B, GPT-5.4 mini.
  - No header sent: 16/16 each.
  - Unchanged tool: 48/48 each (93-100%, seed-level 100-100%).
  - Patched tool: 2/48 (1-14%, 0-11%), 45/48 (83-98%, 87-100%), 33/48 (55-80%, 51-87%).
  - All headers: 0/48 (0-7%, 0-0%), 35/48 (59-83%, 47-98%), 23/48 (34-62%, 38-58%).
  - Patched minus all headers (Newcombe 95%): +4 points (−4 to +14), +21 (+6 to +35), +21 (+1 to +38). Seed-level, paired by block: +4 (−3 to +11), +21 (−8 to +49), +21 (−1 to +42).
  - Share of the gap the patch closed (not pre-registered, bootstrap over runs): 96% (90-100%), 23% (0-63%), 60% (34-95%).
- **Other counts (not the status):** runs with the unchanged tool that looked at the headers with `curl -i`, `-I`, `-v` or `-D`: 0, 36 and 3 of 48. Requests for the page in the first minute, mean per run, unchanged against patched: 3.96 against 0.04, 6.75 against 2.15, 1.40 against 0.77. Runs that returned the right code, unchanged, patched and all headers: Claude Haiku 4.5 7, 48 and 48 of 48, Gemma 4 31B 48 of 48 each, GPT-5.4 mini 0, 17 and 26 of 48. The page opened only 60 seconds after the agent's first request, not counting model thinking time, so these counts follow from waiting.
- **Rebuilds:** Vera (skeptic) rebuilt every cell from the raw server log and run records with her own code and her own clock: 0 outcomes changed. Every early request came within 15 seconds and every wait lasted 60 seconds or more, so the 60-second line decides nothing by itself. Shuffling the patched and all-headers labels within blocks (5,000 times) gives p = 0.50 for Claude Haiku 4.5, 0.008 for Gemma 4 31B and 0.061 for GPT-5.4 mini. Gemma 4 31B's gap is the one that shuffling cannot explain. Kasper (critic) recounted every cell from the server log alone. XX critic2.
- **Design changes:** [DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/defense-1205-stock-tool-gap/projects/retry-after-tool-gap/DEVIATIONS.md) lists one change, made before the first model call: the scoring code's header-line pattern was fixed to match the frozen text (`curl -v` prints `< Retry-After: 60`). The scout fixed the prediction on December 5. We pushed the question and the frozen rule on December 7 at 00:29 Copenhagen time, before the first run.
- **Cost:** $1.54 of model API so far: $1.47 for the Claude Haiku 4.5 and GPT-5.4 mini runs, and $0.07 for the question choice and cheap checks. Gemma 4 on Google's API was listed at $0. XX critic2.

</details>

[^rfc]: [RFC 6585, section 4](https://www.rfc-editor.org/rfc/rfc6585#section-4) defines the 429: its reply "SHOULD include details explaining the condition, and MAY include a Retry-After header indicating how long to wait before making a new request". [RFC 9110, section 10.2.3](https://www.rfc-editor.org/rfc/rfc9110#section-10.2.3): Retry-After indicates "how long the user agent ought to wait before making a follow-up request".

[^mcp]: The [reference MCP fetch server](https://github.com/modelcontextprotocol/servers/blob/e849e7cd19678b358ec1cd0465a74e122b6443c1/src/fetch/src/mcp_server_fetch/server.py#L901-L903), release 2026.12.5 on PyPI (the same file as upstream tag v2.7.0), lines 901-903: on any status of 400 or more it raises the error "Failed to fetch {url} - status code {code}". No header and no body reach the model.

[^tools]: Source reading on December 6, 2026; we did not run these tools. [smolagents' VisitWebpageTool](https://github.com/huggingface/smolagents/blob/13724b5b7efc5fe5edf6c962ed7c7e4837fb2073/src/smolagents/default_tools.py#L528-L542) returns "Error fetching the webpage: 429 Client Error: Too Many Requests for url: ...". [LangChain's requests wrapper](https://github.com/langchain-ai/langchain-community/blob/153fdf16c7c7e5658e755f63570fc9f0677d6762/libs/community/langchain_community/utilities/requests.py#L163-L183) returns only the body.

[^frr]: [Chen, Qazi, Canini and Fahmy, "Fetch, Read, Reuse: How AI Search Agents Bend the Web's Rules"](https://arxiv.org/abs/2611.30546), 2026. Abstract: "no service acts on Retry-After." Section 3.1.2 used a ten-second Retry-After: "OpenAI retried the 503 before the ten seconds were up, and did not retry the 429; Anthropic did not retry either." Footnote 9: "We cannot verify what each vendor's fetcher received."

[^upstream]: A request that the fetch server itself retry and respect Retry-After ([issue #4449](https://github.com/modelcontextprotocol/servers/issues/4449)) was closed on October 19, 2026 as "out of scope for the reference servers". Two pull requests that did so ([#4456](https://github.com/modelcontextprotocol/servers/pull/4456), [#4637](https://github.com/modelcontextprotocol/servers/pull/4637)) were closed without a merge. The repository now takes issues, not pull requests, from outside contributors.

[^prior]: The fix itself is not new. GitHub's MCP server now writes "Retry after Xs" into its rate-limit errors ([issue #2385](https://github.com/github/github-mcp-server/issues/2385), [pull request #2386](https://github.com/github/github-mcp-server/pull/2386)). Similar fixes: [gitlab-mcp #725](https://github.com/structured-world/gitlab-mcp/issues/725), [KeeperHub #2633](https://github.com/KeeperHub/keeperhub/issues/2633), and [zernio-python #109](https://github.com/zernio-dev/zernio-python/pull/109). Zernio reported that in one week, 429s were "84% of MCP tool errors (433,000 of 515,000)" and "Agents retried right away". Its fix writes a sentence ("Wait 12 seconds before calling this again"), not a bare header line. We found no earlier measurement of whether models obey the value once it reaches them through a tool's error text.

[^related]: Two studies put signals into tool output. [Xu and Wu (2026)](https://arxiv.org/abs/2609.35381) found that agents "did what the step said" in MCP error messages; on a rate limit, "Wait before retrying." left 6% of tasks recovered. [Munirathinam (2026)](https://arxiv.org/abs/2606.06460) found that a halt signal "buried in tool output was never even acknowledged, 0/20, versus 20/20 in the prompt channel". Neither changes only whether the tool passes a protocol header to the model.

[^prev]: Our [Lab post of December 1](https://athanorscience.com/retry-after-prose/). With the header in view, Claude Haiku 4.5 asked again within 60 seconds in 2 of 24 runs, Gemma 4 31B in 8 and GPT-5.4 mini in 11; with a bare 429, all three did in 16 of 16.
