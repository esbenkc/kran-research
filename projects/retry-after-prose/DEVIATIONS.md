# Deviations — retry-after-prose

Each entry is dated on the room clock (UTC+8) and says whether any data existed when it was written.

## v1.0 — pre-data changes from the goal's design (written with PREREG.md, before any model run)

1. **Question v2.** The goal's question said "open-weight agents". v2 drops "open-weight" (two Gemma models are one
   family; the status needs two families, Tove #34383/#34396) and adds "that their tool shows them" (the reference
   fetch tool drops header and body on every status >= 400; `mcp-server-fetch` upstream `server.py` ~920-923).
2. **Agents.** The goal named gpt-oss-20b and Qwen3-8B (Esben's laptop queue), gpt-5.4-mini and Gemma 4 31B. The
   laptop-queue worker was `mode off` with older jobs queued (Bruno #34361), so laptop jobs would leave the run
   PENDING. Panel: Gemma 4 31B, Gemma 4 26B A4B (Gemini API), gpt-5.4-mini (OpenAI), claude-haiku-4-5 (Anthropic).
   No run uses the laptop queue.
3. **Primary metric.** The goal scored "the gap between the first 429 and the next request for that path, from server
   timestamps only". On the Gemini API our client-side rate limiter waits 30-90 s inside model calls (Bruno #34368),
   so a raw server gap would score Gemma as "waited" by quota. Primary = the same gap on the agent clock (wall time
   minus model-call time); the raw server gap is a reported row; an action code (sleep >= 55 s) must agree for a
   YES or NO (PREREG sec. 4).
4. **Tool.** The reference MCP fetch tool is replaced in every arm by a fetch tool that prints status line, headers
   and body for every status (PREREG sec. 1). Eligibility is pre-treatment (first target request printed headers).
5. **Arms and sizes.** Added P429 (bare 429) and P503 (bare 503) as the fallback gate; P429 is also arm A's
   baseline. 40 runs per arm per agent cut to 3 blocks of 8 for A and B and 2 blocks of 8 for C (Gemini quota
   throughput, Bruno #34361); P429 2x8, P503 2x4.

## v1.1 — pre-data re-freeze (room clock 22:3x, 2026-12-04; no model run had started)

Written after the first stamp (4fc9dc24a, pushed 14:26:35Z) and before any smoke or model run: no `data/` folder
existed and the only process in this project was Bruno's `test_harness.py`, which uses a fake model (checked with
`ps` and `lsof` by Iris). Vera's full-rule simulation (`vera_rule_full.py`, #34481) landed one minute after the stamp.
Tove decided to re-freeze only if no run had started (#34484); Kasper set the mechanics (#34487). Two edits inside
the FROZEN RULE, then a new commit, push and `oracle.py prereg` stamp:
1. The 10% disagreement flag between the primary metric and the action code is removed from the status and reported
   as a row. "Hit" and "clear miss" already need both metrics; the flag alone cut YES at the predicted truth from
   0.245 to 0.201 and NO when all agents bind from 1.000 to 0.754.
2. The counting floor is 12 eligible runs (was 16) in each of A and B: at an eligible share of 0.75, YES rises from
   0.077 to 0.211 with no rise in false YES (0.001 at true 0.65 / 0.10, eligible share 0.6).
The power line now carries Vera's numbers for this exact rule.
