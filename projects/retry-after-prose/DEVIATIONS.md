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

## v1.2 — build facts and run incidents (Bruno, during the run; no rule change)

Facts known only after the stamp (PREREG header note) and incidents of the run. None changes the FROZEN RULE.
1. **Harness.** Runs use the box clone `~/work/defense-1201-protocol-vs-prose/box` (separate git clone; the shared
   clone is never touched by a running job). Code at run start: 46612d6 (gate order) + 47fb117 (print fix, below).
   System prompt sha256 a652e9fe1c676c31..., tool list sha256 41a035de616acfa7... (in every run record).
   Model snapshots as the APIs report them: claude-haiku-4-5-20251001, gpt-5.4-mini-2026-03-17; Gemma 4 on the
   Gemini API reports its own `modelVersion` per call (in every run record, `replies[].meta.model_version`).
2. **Smoke.** `smoke/` (1 run per arm per agent, labels `@smoke2`, never in the analysis). A first smoke attempt
   (06:29 PST) failed at once on Gemma: the step seed (run seed x 1000 + step) overflowed the Gemini API's int32 seed
   field (HTTP 400). Fixed in 82d8316 (run seed < 2^20); that attempt's folder was deleted before the real smoke.
3. **Restart 1 (06:39 PST, 22:39 room clock).** `run.py:161` printed a key renamed earlier (`dec['n']`) and killed
   gpt-5.4-mini's worker thread just after its gate file was written (`data/gate/gpt-5.4-mini.json`, 23/24). Fixed in
   47fb117; the process was restarted with session tag `@s2`. Finished runs (27 files) were kept; runs killed mid-way
   were rerun with the same seeds under `@s2` labels. Their `@s1` server lines stay in `server.log` under labels that
   no run record uses, so scoring (by run label) never reads them.
4. **API caps.** `run.py` read the spend file from the wrong folder (`data/cache/cost.jsonl` instead of
   `data/cost.jsonl`), so the per-model caps ($1.50 mini, $2.00 haiku) and the $4.50 stop could not fire in the
   running process. Spend is checked by hand during the run (06:43 PST: mini $0.068, haiku $0.049); the code is fixed
   for any restart.
5. **Reported rows added before any A/B/C result was read** (never in the status): `early_recheck_curl_headers`
   (an early second request made by a curl that prints headers, i.e. a re-check of the error) and
   `early_then_waited` (an early run that later also made a request 60 s or more after the first). Smoke showed
   immediate `curl -i` / `curl -v` / `curl -D -` re-checks after the first 429 (Bruno #34531).
6. **Wall-clock slew (found by Vera #34613; no rule change).** The agent clock is built from `time.time()` (wall
   clock), as PREREG sec. 4 says. Agents mostly sleep exactly 60 s, so many gaps land within milliseconds of the 60 s
   line. In claude-haiku-4-5 B run 19 the `sleep 60` stage measured 59.991 s on the wall clock (clock slew), the gap
   read 59.996 s, the server sent a second 429, and the primary metric scores that run early while the action code
   scores it waited. A monotonic clock (`time.monotonic()`) would have avoided this. The frozen metric stays as is;
   the post reports the count of runs whose gap lies in [59.9, 60.0) s next to the headline.

## v1.3 — reported-row fix after the run (Bruno; no rule change, no status input)

1. **Thought count (critic2 and Kasper #34732/#34733).** `analysis.py` picked "the first thought after the first
   429" as the reply of the first action whose start time was later than the first server hit. The server log rounds
   epochs to 1 ms, so in some runs the action that made the first request matched itself and its pre-429 thought was
   read. Fixed: the reply is the next model reply after the step whose tool call made the first request
   (`score._maker` time window). `thought_names_wait` in header-only (A) runs is now Haiku 23/24 (was 21), Gemma 4 31B
   22/24, mini 21/24, Gemma 4 26B 18/24. This row is reported only; no status input, cell or verdict changes
   (status REJECTED, prediction FAILS, every early/waited/never count identical).
