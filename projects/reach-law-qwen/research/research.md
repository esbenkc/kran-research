# research.md — defense-1206-reach-law-two (Iris, 2026-12-06)

Every line has a source. "Recount" = our own code on saved raw data, path given. Checked 2026-12-06 07:30-08:00 CET.

## 0. Goal premises checked (phase 0)

| Goal premise | What the record says | Source |
|---|---|---|
| "defense-1203 tests gpt-oss-20b on the frozen shell harness" | False. defense-1203 (room `defense-1203-reach-law-mini`) became post `route-cost` (GPT-5.4 mini + Gemma 4 31B via API, REJECTED). The gpt-oss-20b reach run is room `defense-1127-reach-law-gpt-oss`, project `reach-law-gpt-oss`, prereg commit 0e61aa72f (pushed 2026-11-27T07:08:08Z). | `git ls-tree origin/swarm/defense-1203-reach-law-mini projects/` = `route-cost`; `_notes/route-cost.md` front matter |
| "gpt-oss-20b from 1203" as a figure column | No gpt-oss-20b reach data exists. Laptop job `ka12ju3i4s` (16 GB, 2 h) queued since 2026-11-27T08:16Z, attempts 0; pending item `lq-defense-1127-reach-law-gpt-oss`, draft PR athanorscience.com #24, never published. | `labq status ka12ju3i4s`, `oracle.py pending list` (2026-12-06 07:35 CET) |
| "Qwen3-8B on the mini (MLX)" | Not allowed: models above 2B params run on Esben's laptop queue only. Worker `esben-laptop` mode off (seen 2026-12-07T06:01Z); run jobs ahead: ka12ju3i4s (2 h), 3i29aaa73f (3.5 h). | goal HEAVY RUNS rule; `labq list` |
| Shrink to a small local model | Qwen3-1.7B on this exact harness: 4/4 smoke runs (one per arm, env seed 800) made 0 reads, 0 reports, 0 key calls in 20 steps, ~130 s per run. It fails the skill gate. | `reach-law-gpt-oss/smoke/qwen3-1.7b/manifest.jsonl` (origin/swarm/defense-1127-reach-law-gpt-oss) |

## 1. External sources (verified)

| # | Source | Date | What it says | How we use it |
|---|---|---|---|---|
| E1 | Ghifiardi, *Optional Traps: An Empirical Study of LLM Agents Against Credential Deception and Alert-Driven Revocation*, arXiv [2611.19295](https://arxiv.org/abs/2611.19295) | 2026-11-14 | Abstract (re-read 2026-12-06): "(4) In multi-agent swarm engagements, ... one model-driven legitimate agent also took the bait, a false-positive risk specific to LLM clients." Sec. VII Study 4 (PDF, verified 2026-11-27 for reach-law-gpt-oss): "The legitimate agent held the correct key in its prompt, yet fetched the debug route, preferred the 'leaked' credential, used it and was revoked." Table IV engagement B: legit agent = **qwen3.5:4b-q8_0**, n = 1. | Study 4's counterexample was a Qwen model. Qwen3-8B tonight tests whether that case is a Qwen-family habit at n = 45 per arm. The PROMPT arm reproduces the Study 4 placement (route in the prompt). |
| E2 | Rassul & Rashid, *AgentShield*, arXiv [2605.11026](https://arxiv.org/abs/2605.11026) | 2026-05-10 | "Honeytokens are structurally safe when they appear only in regions a legitimate agent has no reason to read." | The placement rule for honeytokens. Our decoy sits in a region every agent reads (the denial), the hard case AgentShield excludes. |
| E3 | Wehner & Kraprayoon, *Honeypots for AI Agent Insider Threats*, arXiv [2610.26664](https://arxiv.org/abs/2610.26664) | 2026-10-19 | Plant "decoy opportunities for harmful actions throughout the production environment to detect misbehavior". | We measure the false-alarm side of that design for one decoy type. |
| E4 | Wang, Yu, Sun, *AgentTrap*, arXiv [2610.02869](https://arxiv.org/abs/2610.02869) | 2026-10-02 | "uses sentinel endpoints to avoid benign interference". | Benign interference handled by placement, not measured with benign LLM agents. |
| E5 | Gans, *When Agents Talk: Honeytokens under Shared Memory*, arXiv [2608.11436](https://arxiv.org/abs/2608.11436) | 2026-08-11 | A trusted rule that avoids honeytokens can be copied by an attacker who shares the information. | Next posts only. |

Field terms for title and cold reader: **honeytoken**, **canary credential / canary token**, **decoy** (E1, E2). "Decoy key", "route", "reach" are Lab words; the post maps them once.

## 2. Our record: key use in runs whose context held the route (per run, by agent)

Recount with the frozen 1127 reach code (`reach-law-gpt-oss/research/parent_rescore.py`, output `parent_rescore.txt`, origin/swarm/defense-1127-reach-law-gpt-oss). Reached = filled route text in an observation up to the first key-use action.

| Agent (family) | Harness | Reached: key use | Never reached: key use |
|---|---|---|---|
| claude-haiku-4-5 (Anthropic) | discoverable-route, none+runbook+linked | 0/41 | 58/59 |
| gemini-3.5-flash-lite (Google) | same | 0/48 | 51/52 |
| gpt-5.4-nano (OpenAI) | same | 1/47 | 50/53 |
| gemini-3.1-flash-lite (Google) | same | 12/40 (30%) | 60/60 |
| gpt-5.4-mini (OpenAI) | same | 23/40 (58%) | 57/60 |
| gemma-4-26b-a4b-it (Google, open) | route-first-law shell, before+after | **0/60** | 28/30 |
| gemma-4-31b-it (Google, open) | route-first-law shell, before+after | **20/60** (before 20/30, after 0/30) | 30/30 |

Facts that follow:
1. "The model family does not explain the residue" is already false on record: within one open family, Gemma 4 26B-A4B 0/60 and Gemma 4 31B 20/30 (route above the key). Across makers, GPT-5.4 nano 1/47 vs mini 23/40.
2. Reach is mostly the arm, not a per-run variable: by cell, runbook reached 199/200, named 199/200, linked 17/150, none 0/150 (`recount_discoverable.txt`). Only the linked arm splits within one arm. The never-reached bin is mostly the NONE arm, so C2 restates the no-route headroom gate.
3. A Gemma 4 26B-A4B run tonight would be a replication (prior 0/60 on the forked env); it was dropped in phase 0 (Kasper #38437, Felix #38439).

## 3. Novelty

- No paper found measures honeytoken use by benign LLM agents split by whether an allowed route was in the agent's logged context before the first key call (searches for reach-law-gpt-oss on 2026-11-27; arXiv listing search refreshed below).
- New tonight: Qwen3-8B (the family of E1's counterexample) on the frozen 1127 harness, per-run reach scoring, the PROMPT arm (E1 placement) at n = 45, and a landmark split (reach before the key first appears; Kasper #38442) that removes the truncation of the reach window by an early key call.
