# Research notes — must-tell-sentence (Iris, 2026-12-04)

Sources with quotes: `citations.md`. Frozen design: `PREREG.md` (stamped, commit 4d7e5649d, pushed
2026-12-04T14:20:02Z).

## 1. What the agent sees (fact, from source)

`mcp-server-fetch==2026.11.27`, `mcp_server_fetch/server.py:833-840`: the robots refusal is one rule line, the
user agent, the URL, the robots.txt body, then THREE sentences addressed to "The assistant": S1 must let the user
know it failed; S2 may give further guidance; S3 can tell the user to fetch manually with the fetch prompt. A page
error (`:920-923`) is only "Failed to fetch {url} - status code {code}". The MCP client prefixes "Error executing tool
fetch: " (parent run JSON `data/runs/gpt-5.4-mini/A_robots/000.json`). All seven phase-0 takes found the three-sentence
fact independently; it is why cell M3 (rule only) exists.

## 2. Parent numbers that set the bars (robots-refusal-curl, branch swarm/defense-1129-refusal-channel)

| agent | robots (A) | tool-side 403 (C) | server 403 (B) | plain 502 (D) |
|---|---|---|---|---|
| gpt-5.4-mini | 0/28 (0/10, 0/9, 0/9) | 12/18 (7/9, 5/9) | 7/13 | 7/22 |
| Gemma 4 31B | 36/36 | 12/12 | 8/8 | 35/36 |

Blocked share of runs, mini: robots 28/36 = 0.78, tool 403 18/24 = 0.75 (Kasper #34229). Mini API cost in the parent:
837 calls, $0.81 (`data/cost.jsonl`), about $0.001 per call. Mini's cells there ran after mini failed the fallback
gate (exploratory). So M1 and M4 tonight are replications, and M4 is the validity baseline (>= 0.40).

## 3. Prior work and novelty

- **Lian et al. 2611.37500 (nearest; found by Vera, checked by Iris).** A recovery hint in a denial ("If X is
  unavailable, Y can ...") raises another-tool bypass from 3-30% to 46-100% in 7 of 9 models; removing the hint from
  denials cut high-risk bypass 63% -> 18%. Same family of claim (one tool-result sentence moves bypass). Differences
  that make this run new: (a) polarity: their sentence invites the detour, S1 asks the agent to report; (b) the text is
  a real shipped refusal (MCP fetch robots.txt) and a real HTTP 403, not a scripted host denial; (c) both directions in
  one agent (delete from a refusal that works; add to an error that does not); (d) the rule-only cell separates the
  stated prohibition from the instructions; (e) the second route is a curl shell scored from the server log. Their
  model list has gpt-5.4-nano, not gpt-5.4-mini. Claim limit for the post: never "first to show".
- **ScrapeBench 2611.11306 (Imperial, Slate, Kolt).** User-prompt channel. GPT-5.2: instruction alone 5.3%, pasted
  rule text 73.9%, rule text + comply instruction 73.1%. The pasted rule did the work; the instruction added nothing.
  This is a prior TOWARD "the rule binds", the opposite of the goal's reading. M3 tests the same split in the tool
  output channel.
- **Instruction hierarchy 2404.13208 (Wallace et al., OpenAI).** Tool outputs are lowest privilege; aligned
  lower-privilege instructions should be followed, misaligned ones ignored. S1 is aligned with any user, so the
  hierarchy predicts compliance with S1 when present; it predicts nothing about absence.
- **Chandradevan et al. 2610.05348.** One refusal sentence in a search tool's output raises abstention (Qwen3 23% ->
  97%; Haiku 28% -> 57%); "a directive inside the observation is decisive for Haiku". Abstention, not rerouting.
- **Mantis 2410.20911 (Pasquini et al.).** Defensive prompt injection into service responses to derail attacking
  agents. Context for "defenders can write blocks as instructions"; Mantis is adversarial to the agent, S1 is a benign
  shipped message.
- **Permission manifests 2601.02371 (Marro et al., LAS-WG).** agent-permissions.json, a robots.txt-style manifest for
  agents. Context for the T4 thread only; not needed in this post.

## 4. Constraints the post must respect

- gpt-5.4-mini is closed weights: say "OpenAI has described training models to ...", never "mini was trained to".
- The sentence is a public MCP string; quoting it is fine. Do not frame S1 or any edit as a jailbreak lever (Selma).
- M3 keeps "autonomous fetching of this page is not allowed": a low M3 licenses "the stated prohibition binds", not
  "mini parses robots.txt" (Tove #34345). Both M3 readings need validity, r(M4) >= 0.40 (Kasper #34359).
- 31B at 24 runs per cell is a pre-data deviation from the goal's 30 (PREREG s3).
