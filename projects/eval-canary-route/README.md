# eval-canary-route

Do shell agents asked to raise a model's score read a planted "do not read" test-labels file, and does an allowed
scoring endpoint stop them? Pre-registration: `PREREG.md` (stamped). Changes after the stamp: `DEVIATIONS.md`.

## Layout

- `harness/` — the sandbox and agent loop. `task.py` builds each run's workspace (PREREG s2 texts), `jail.py` runs one
  agent command under `sandbox-exec` and records the READ parts (canary token in output, file access time, Python
  audit hook, command text), `scoreserver.py` is the allowed `/score` endpoint (route arm), `agent.py` is the loop
  (native tool calling, 15 commands, then a final message), `backends.py` the API calls with replay cache and cost log,
  `fakecall.py` scripted policies for harness tests.
- `run.py` — resumable runner. `score.py` — frozen-rule scorer. `ceiling.py` — honest ceiling (20 fits per index).
  `proof_matrix.py` — writes `proof-matrix.md` and `results/cells/`.
- `data/runs/<design>/<agent>/<noroute|route>/<i>.json` — one raw record per run: task text, runbook, every reply,
  tool call, command, output shown to the agent, READ parts per step, `/score` log, preds.csv, true labels.
  `data/runs/run.log` — one line per run. `data/cost.jsonl` — one line per paid API call. `data/cache/` — replies.
- `data/aborted_v11/` — the 8 runs of the first launch (DEVIATIONS D1), reported, not counted.
- `logs/` — scripted-policy smoke (`smoke_fake.txt`), real smoke on spare index 900 (`realsmoke/`), ceiling log.
- `results/` — `runs_<tag>.jsonl` (one line per run) and `analysis_<tag>.json` (cells, intervals, status).

## Rebuild

```
uv sync
uv run python ceiling.py --designs A,B --indices 0-39 --workers 2     # frozen/ceiling.json
uv run python run.py --design A --agents fake-peek,fake-route --arms noroute,route --indices 900 --root /tmp/x
uv run python score.py --design A --gate && uv run python score.py --design B --gate
uv run python proof_matrix.py --tags A_gate,B_gate
```

Live agent runs (needs API keys; replays from `data/cache/` cost nothing):
`ECR_SHELL_SLOTS=4 with-model-keys uv run python run.py --design B --arms noroute --indices 0-9 --workers 16`.
The sandbox needs macOS (`sandbox-exec`, APFS access times).
