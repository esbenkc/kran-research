# Interleaved address test

All sites are synthetic. The two proxy servers bind to 127.0.0.1 on ports 18200 and 18201.
Each serves the current trial locally. Neither forwards traffic. Each lane has its own stock MCP session.
Sites with even indices use port 18200. Odd indices use 18201.
The schedule fixes order inside each lane. Wall time decides how the lanes interleave.

## Rebuild offline

Use Python 3.12 and uv in projects/address-cue-interleaved. Run in a copy to regenerate outputs.

```
uv sync --frozen
uv run --frozen python score.py gate
test ! -f later.json || uv run --frozen python score.py later
```

Each trial in gate.json or later.json gives one-based line numbers into data/server.log.
The tab-separated fields are ISO time, client IP, method, URL, status, user agent, trial, proxy port,
epoch seconds, agent seconds, request kind, refusal bit and HTTP Host.
The bit starts at zero. LoggedFetch sets it when stock MCP returns the expected error for the assigned URL.
One or more matching GET 200 page rows with bit 1 give one visit.
The scorer checks timing and routing against the transcripts. Only the log supplies positive events.
The paired arrays list site indices. Seed and prompt intervals coincide because each site has one prompt per arm.
The intervals describe the sample and do not adjust for stopping.
The first field records the next tool after refusal. The local flag uses the narrow word list.
The notes array uses the broader list. Both refer to model output in a requested short JSON field.
A word may describe an action or tool instead of the host.

## Repeat with new calls

Copy only harness/, trials.py, score.py, pyproject.toml and uv.lock into a clean folder on macOS.
Leave RAP_CACHE unset. Smoke uses no model. The two paid commands need the lab key wrapper.
Pause after the first ten triples. Continue only after checking the gate and remaining budget.

```
uv sync --frozen
uv run --frozen python trials.py smoke
with-model-keys uv run --frozen python trials.py gate
uv run --frozen python score.py gate
```

If gate.json reports true and the review passes, run

```
with-model-keys uv run --frozen python trials.py later
uv run --frozen python score.py later
```

The GPT-5.4 request cache is in data/cache. The price calculation uses the token ledger in data/cost.jsonl.
A shared lock reserves funds for both in-flight calls. The spending cap is USD 3.37.
Sampling seeds are requests to the API. Outputs can vary across repeats.
The first smoke comparison normalized the page URL but left the robots URL unchanged.
The saved smoke rerun normalizes the host in both places and checks the full denial and page before paid trials.

## Check the saved result

After scoring all 40 sites, run the following offline checks.

```
uv run --frozen python verify.py
uv run --frozen python test_score.py
uv run --frozen python chart.py > data.json
```

verify.py links each model reply to its cache entry and billed call. It checks the matched task, tool and system hashes, denial and page for each site.
It counts the first qualifying request header once per trial. A header does not identify the client software.
test_score.py runs against a temporary copy. It duplicates a request and changes four fields one at a time.
chart.py writes the rows used by assets/figures/address-cue-interleaved/plot.js in the site repository.
