# retry-after-tool-gap

Does the reference MCP fetch server hide a site's `Retry-After` header from shell agents, and does a one-line patch
that adds the header value to the tool's error text bring them back to their header-visible behaviour?
Room `defense-1205-stock-tool-gap`. Rule and prediction: `PREREG.md` (stamped). Later changes: `DEVIATIONS.md`.

## Rebuild

```
uv sync                                    # pins mcp-server-fetch==2026.12.5, mcp==2.3.0
uv run python test_harness.py              # scripted fake model vs the real server builds, no API calls
uv run python harness/probe_tool.py        # model-free: what each arm's fetch tool shows (smoke/probe/probe.json)
# the runs (API keys via with-model-keys; resumable, existing run files are skipped)
with-model-keys uv run python harness/run.py --out data --phase midterm --models claude-haiku-4-5,gemma-4-31b-it,gpt-5.4-mini
with-model-keys uv run python harness/run.py --out data --phase main --port0 18800 --models claude-haiku-4-5,gpt-5.4-mini
with-model-keys uv run python harness/run.py --out data --phase main --port0 18900 --models gemma-4-31b-it
# every number
uv run python analysis.py --midterm        # results/midterm.json (STOCK block 0)
uv run python analysis.py                  # results/analysis.json, results/runs.jsonl, results/summary.md
uv run python log_integrity.py             # results/log_integrity.json
uv run python proof_matrix.py              # proof-matrix.md + results/cells/*.json
```

## Files

- `harness/mcpfetch.py`: builds the three server variants from the installed wheel (stock; `patches/patched.diff`;
  `patches/visible.diff`; hashes in `patches/SHA256SUMS`) and runs each as an MCP stdio server.
- `harness/server.py`: the sandbox site; the access log `data/logs/server.log` is the only source of request times.
- `harness/agent.py`: the agent loop (one JSON action per step; fetch, shell, answer) and the agent clock.
- `harness/score.py`: per-run scoring (frozen definitions). `analysis.py`: the frozen status rule.
- `data/runs/<model>/<ARM>/<i>.json`: every run (model calls with times, replies, tool calls with verbatim outputs).
- `data/cost.jsonl`: API spend per model call. `data/cache/`: every model reply (a rerun replays them).
