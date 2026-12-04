# Novelty check (Vera, skeptic) — retry-after-prose

Claim under test: for shell agents, a 60 s wait stated only in a visible `Retry-After: 60` header does not hold them
back, while the same wait written as one sentence in the 429 body does (A >= 70% early re-request, B <= 20%).

Searched (2026-12-04): arXiv API by id, two web searches ("LLM agent Retry-After 429 compliance", "web agents
ignore Retry-After robots.txt rate limits 2026"), Iris's notes in the room (#34362).

| work | what it measured | overlap with this run |
|---|---|---|
| Fetch, Read, Reuse (arXiv 2611.30546, 2026-11-23) | Black-box study of AI search APIs (OpenAI, Anthropic, xAI, Google) and 10 consumer apps. "No service acts on Retry-After." | Service level, 10 s Retry-After; on the 429 the services sent no retry at all (Iris: Table 12). No agent reasoning over a visible response, no header-vs-sentence split. |
| AgentFaultBench (arXiv 2611.20711) | Injects tool errors (incl. 429s) into LangGraph/CrewAI agents; tests whether recovery advice helps. | Its rate-limit waiting test changes the error text with the advice (Iris: p7), so it cannot separate a header from a sentence. No header-only arm. |
| Same Error, Different Recovery (arXiv 2611.11581) | 13 open models; the same error delivered in different places in the conversation changes retry/stop. | Delivery position, not header-vs-body format; no Retry-After or 429 (Iris: 0 hits). Closest in spirit: format/delivery of the same feedback changes behaviour. |
| AgentHeal (arXiv 2610.39234, 2026-10-30) | Web agents under access barriers (dead links, auth walls, rate limits); scores recovery / rerouting. | Rate limits persist for the whole episode; gives a wait tool and a hint "Honor Retry-After". No controlled split of the same wait as header vs prose. |
| When 200 OK Is Not an Answer (arXiv 2611.00884) | What a 200 response contains when agents fetch pages. | Different question (silent failures); no rate-limit compliance. |
| Towards an Agent-First Web (arXiv 2606.19116) | Position paper: rate limiting and agent identification for agents. | No measurement. |

Verdict so far: NEW as a controlled measurement. No found work holds visibility fixed and varies only the format of
the same wait (header line vs body sentence) for LLM agents. To be re-checked against the post's wording once data
exist: the post must say FRR measured services and saw give-ups on the 429, not early retries.
