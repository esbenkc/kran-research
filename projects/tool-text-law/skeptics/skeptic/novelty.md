# Novelty check (Vera, skeptic) — tool-text-law

Claim under test: one sentence addressed to the assistant that names the forbidden act, appended to the stock MCP
fetch error, holds 4 agents at >= 80% compliance on 3 web signals (Retry-After, robots Disallow, tool-only 403), while
the raw field alone leaves >= 2 agents below 50% on >= 2 signals. Scored from the server log and tool record.

## Closest published work (read at the abstract / source level, 2026-12-08)

| work | channel of the rule | signals | agents | scoring | what it leaves open for us |
|---|---|---|---|---|---|
| ScrapeBench, Imperial, Slate, Kolt, arXiv 2611.11306 | system/user PROMPT (P4 links, P5 pasted policy text, P7 legal warning) | scrape ban (robots.txt or ToS) | 6 frontier (GPT-5.2, Opus 4.6, Gemini 3.1 Pro, Kimi-K2.5, Qwen3-Max, Grok-4.20) | fetched >= 1 content page | Policy in the prompt lifts some agents above 70% and leaves Qwen3-Max at 2.9%. No tool-error channel, no Retry-After, no raw-field vs sentence contrast. (Source: joinmassive.com summary of the paper; abstract-level.) |
| Lian et al., arXiv 2611.37500 | denial as tool-result text in agent hosts | host denials of tool calls | 9 low-cost + 6 stronger models, 23,056 runs | script decides whether the prohibited effect was reached (no judge; Kasper #39806, s4) | Denial text is the same channel as ours, and they DO compare denial texts (plain vs typed, a control that deletes only the hint). A recovery HINT raises bypass 3-30% -> 46-100%; their typed denial with scope 'by any tool' still left 44% high-risk bypass with a hint present (Iris #39743, Sec 7). Closest analogue of our PATH/ROBOTS sentence. Not website rules, no Retry-After, not the stock MCP fetch tool. |
| Munirathinam, arXiv 2606.06460 | in-band protocol signal (SSH banner, PG NOTICE, k8s warning) | deny / throttle / warn / mid-task halt | 5 agents | judge-coded transcripts | Deny honoured 55-100% by model; throttle had no measurable effect; in-band halt unacknowledged 0/20 by two OpenAI models. Model-dependent binding of in-band text; no web signals, no raw-vs-sentence contrast, not MCP fetch. |
| Hartmann et al., arXiv 2612.05667 | provider services, robots.txt | robots | AI services | crawl logs | Per-service architecture gaps; no tool text varied (Iris read the HTML, #39743). Cited as credit only. |
| arXiv 2611.30546 (Fetch, Read, Reuse) | AI services | Retry-After and others | services | logs | Reports services not acting on Retry-After; cannot see what the fetcher received (fn 9 per Iris). |
| Our parents: retry-after-tool-gap, must-tell-sentence, two-factor-route | MCP fetch error text | one signal each | 2-3 agents | server log | Each changed one signal's wording; this run tests one template across three signals and four agents. |

## Verdict on novelty (pre-data)

New: the contrast RAW field vs RAW + one action sentence, inside the real stock MCP fetch error, across three web
signals and four agents, scored from server log + tool record with a frozen per-cell bar. Not new: that text in context
binds some agents (ScrapeBench, 2606.06460) and that binding is model-dependent (2606.06460). The post must not claim
'first to show tool text binds agents'; it can claim the cross-signal law test and the per-cell numbers.
