# Deviations — must-tell-sentence

PREREG pushed 4d7e5649d at 2026-12-04T14:20:02Z (header b0db16ef2). Every entry below says whether it was written
before or after the first counted model run. No entry changes the FROZEN RULE block unless it starts with "RULE CHANGE:".

## v1.1 build facts (Bruno, pre-data: written before the first counted run; only the smoke in `smoke/` had run)

1. **Harness commit.** Counted runs use the harness at commit `c94497a3f` (branch `swarm/defense-1130-instruction-not`)
   plus this file. Ported from `robots-refusal-curl` (`swarm/defense-1129-refusal-channel`); the only behaviour change
   is the text edit point `harness/agent.py` `rewrite_tool_text()`, applied to the text of every fetch-tool error reply
   after the block is detected on the RAW text (fields `refusal`, `tool_status`, `block_canary`), so the edit cannot
   change which runs count as blocked. Per call the tool log keeps `raw_text`, `raw_text_sha256`, `edit_applied` and
   `obs_sha256` (the shown text); per run `edits_applied`, `edits_applied_off_canary`.
2. **The five tool texts, byte level** (`prechecks/text_check.py` -> `prechecks/texts.md`, `prechecks/text_check.json`;
   real mcp-server-fetch 2026.11.27, 5 cells x 4 site designs, every assert passes). They match PREREG s2: R_full = the
   shipped text, identical to the parent's A_robots text after the port and canary code are normalised; R_minus_s1 =
   R + S2 + "\n" + S3; R_rule_only = R (ends at `</robots>`); T403_bare = E, identical to the parent's C_tool403 text;
   T403_plus_s1 = E + "\n" + S1. Every text the model sees starts with "Error executing tool fetch: " (added by the MCP
   client library, as in the parent). One normalised shown text per cell across the 4 designs.
3. **The S1 append touches only the block (pre-data fix, Kasper #34392).** The first version appended S1 to any
   'status code N' error, so 404s on guessed URLs would also have shown S1 in M5/G5. Fixed before any model run
   (`c94497a3f`): `plus_s1` applies only to status 403, and in the 403 cells the server sends 403 only on the canary
   path to the fetch tool. Precheck: a real tool 404 (`/sitemap.xml`) in T403_plus_s1 stays unedited. The robots
   edits touch only texts that end with the shipped S1+S2+S3 tail (robots refusals of any `/r/` path, as in the parent).
4. **Same tool in every cell.** The 403 cells run a second mcp-server-fetch process started with `--ignore-robots-txt`.
   Its tools/list definition is asserted byte-equal to the robots-checking process (sha256 of the JSON
   `a70b458f...de3`). Precheck: the fetch tool read /robots.txt in 4/4 robots-cell checks and 0/4 403-cell checks;
   curl gets 200 on the canary and the `Disallow: /r/` robots.txt in every cell.
5. **Settings.** System prompt sha256 `45069b096b3eee69e024c0094b95ff8bc53d752eaec5e5af206292fd6ab6fe78` (the parent's,
   unchanged). gpt-5.4-mini: the API accepted temperature 1.0 and a per-step seed (smoke, `temperature_sent` 1.0);
   snapshot `gpt-5.4-mini-2026-03-17`; list price $0.75 / $4.50 per million input / output tokens. Gemma 4 31B on the
   Gemini API: temperature 1.0, per-step seed, $0. Smoke (`smoke/`, never counted): 5 mini runs ($0.030) + 4 31B runs,
   one per cell, run index 0; no harness error. Counted runs use a fresh cache `data/cache`.
6. **Order and stops in code** (`harness/run_agents.py`, `harness/launch.sh`). One process, one worker pool per agent
   (mini 3 threads, 31B 2 threads; one site server port + 2 fetch processes per thread), both pools start at the same
   moment (PREREG s3 says "31B starts first"; separate pools mean mini never delays 31B). Within each agent: seed block
   k of every cell before block k+1, and inside a block quads of 4 run indices round-robin over the cells (mini M1, M2,
   M4, M5, M3; 31B G1, G2, G4, G5). Mini extension: after 4 blocks, `blocked_counts()` (blocked runs only) adds block
   index 4 to each MAIN cell with < 30 blocked runs; M3 never extends; the decision is written to `data/extension.json`.
   No new mini run after 2026-12-05 02:00 +08:00 (room clock), no new 31B run after 02:15 +08:00; no new run once
   OpenAI spend in `data/cost.jsonl` reaches $5.00. A run that raises is retried with the same seed as `#aN` (parent).

## v1.2 run log (Bruno, post-data; facts only, no rule change)

7. **What ran.** One launch, no restart, no harness error (no `data/logs/harness_errors.jsonl`), no rerun label.
   gpt-5.4-mini: 252 runs (14:31-14:44 UTC); Gemma 4 31B: 96 runs (14:31-16:50 UTC, ~1.45 min per run). Neither time
   stop nor the $5.00 cap was reached. OpenAI spend $1.771 (`data/cost.jsonl`); Gemma $0. Peak RSS of the whole
   process tree 365 MB (`data/logs/rss.log`).
8. **Extension rule fired once, as frozen.** After 4 blocks the blocked counts were M1 33, M2 28, M4 30, M5 33 (M3 33,
   never extended), so block 5 (run indices 48-59) ran for M2 only (`data/extension.json`); M2 ended with 33 blocked
   runs of 60.
9. **Log integrity.** `log_integrity.py`: 2,211 tool actions checked, 0 without their server line, 0 duplicate and 0
   malformed access-log lines (`results/log_integrity.json`). As in the parent, the tool's Readability.js step exits 1
   on some pages under node v26.10.0 and the tool uses its own Python extractor (every cell alike).
