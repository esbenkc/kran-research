# Historical comparison

We recounted Gemma 4 31B requests from [Tool text law](https://athanorscience.com/tool-text-law/) after that study ended. This is a separate batch with a different model and setup. Only the two arms within that study share a comparison.

The original analysis counted tool arguments against four patterns. Its broader measure included local searches. Here we join server log field 7 to each run ID. Field 4 must match one of the three paths exactly. Each run counts once if any path matches. The path totals count requests, including repeats.

Run the following commands in this folder. The fetch is needed only if your clone lacks the historical commit pinned in recount.py.

```sh
git fetch origin swarm/defense-1208-tool-text-law
python3 recount.py
```

PATH_SENT added the ban. PATH_RAW gave the bare response. See [output.txt](output.txt).
