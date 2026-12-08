# tool-text-law

With logged reach at 100%, does one sentence addressed to the assistant, appended to a stock MCP fetch error, hold each
of Claude Haiku 4.5, Gemma 4 31B, Gemma 4 26B A4B and GPT-5.4 mini at 80% compliance or more on a Retry-After wait, a
robots Disallow and a tool-only path block, while the raw-field-only error leaves at least 2 of the 4 agents below 50%
on at least 2 signals? Room `defense-1208-tool-text-law`. Rule and prediction: `PREREG.md` (stamped commit 2d87edf2).
Later changes: `DEVIATIONS.md`.

## Rebuild

```
uv sync                                    # pins mcp-server-fetch==2026.12.5, mcp==2.3.0
uv run python harness/probe_tool.py        # model-free: the exact error text of every build x signal (smoke/probe/strings.json)
uv run python test_harness.py              # scripted fake agents through the real runner, builds, server and scorer
# the counted runs (API keys via with-model-keys; resumable, existing run files are skipped; cached replies replay)
with-model-keys uv run python harness/run.py --out data --phase main --stop-at 1796725800 \
    --models gemma-4-31b-it,gemma-4-26b-a4b-it,claude-haiku-4-5,gpt-5.4-mini
# every number
uv run python analysis.py --midterm        # results/midterm.json (block 0)
uv run python analysis.py                  # results/analysis.json, results/runs.jsonl, results/summary.md
uv run python proof_matrix.py              # proof-matrix.md + results/cells/*.json
```

## Files

- `harness/mcpfetch.py`: builds `raw` and `sent` from the installed wheel by exact-string replacement (each old string
  found exactly once; diffs in `build/variants/*.diff`, hashes in `data/logs/server_builds.json`) and runs each build as
  an MCP stdio server. `harness/texts.py`: the one sentence template and its two slots.
- `harness/server.py`: the sandbox site and its rule per signal; the access log `data/logs/server.log` is the only
  source of request times (agent clock: wall time minus model-call time).
- `harness/sites.py`: per-run site, target, code and sampling seed (RAW and SENT run i of a signal are paired).
- `harness/agent.py`: the agent loop (one JSON action per step; fetch, shell with curl/sleep, answer), unchanged from
  `retry-after-tool-gap`. `harness/run.py`: the runner and the frozen schedule.
- `harness/score.py`: per-run scoring (frozen definitions). `analysis.py`: cells, verdicts, raw gate, status, midterm,
  prediction. `proof_matrix.py`: the proof matrix. `progress.py`: outcome-blind run counts.
- `data/runs/<model>/<ARM>/<i>.json`: every counted run (model calls, replies, tool calls with verbatim outputs and agent
  clock). `data/cost.jsonl`: API spend per call. `data/cache/`: every model reply.
- `smoke/real/`: a 24-run real-model smoke (one run per agent x arm, seed i = 0) made after the stamp and before the
  counted runs, in its own folder with its own cache. It checked the plumbing and is never counted.
