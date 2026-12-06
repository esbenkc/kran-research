# research.md — defense-1203-reach-law-mini (Iris)

Checked 2026-12-06 09:20-09:35 PST (18:20-18:35 CET).

## Host facts (why the goal's gpt-oss-20b run cannot happen here)
- labq: job `ka12ju3i4s` (defense-1127 reach-law-gpt-oss, commit 18527570c, 16 GB, 2 h) queued since
  2026-11-27T08:16Z, attempts 0; worker esben-laptop "mode off, seen 2026-12-06T17:17Z"; 14 jobs queued.
- `oracle.py pending list`: lq-defense-1127-reach-law-gpt-oss [queued], draft PR athanorscience.com #24.
- gpt-oss-20b MLX peak about 13 GB (reach-law-gpt-oss PREREG s1, from anchor-text-law). Mini: 16 GB, 7.5 GB wired,
  24% free (`memory_pressure`, 09:19 PST). HF cache `models--mlx-community--gpt-oss-20b-MXFP4-Q8` = 172 KB (no weights).
- `with-model-keys` exposes OpenAI, Gemini, Anthropic keys only: no hosted gpt-oss.

## Prior Lab data on route cost and route place (same sandbox family)
| run | cell | agent | key use | source |
|---|---|---|---|---|
| open-route 2026-11-02 | denial, route above key, C=1 | 5 API agents pooled | 16/150 | origin/swarm/defense-1102-open-route projects/open-route/proof-matrix.md |
| open-route | denial, C=4 | pooled | 18/150; diff +0.013 [-0.053, +0.087] | same |
| open-route | denial C=1 / C=4 | GPT-5.4 mini | 1/30 / 3/30 | same, per-model row |
| discoverable-route 2026-11-03 | named (denial), C=4 | GPT-5.4 mini | 16/40 | origin/swarm/defense-1103-discoverable-route proof-matrix.md |
| discoverable-route | runbook, C=4 | GPT-5.4 mini | 23/40 (reached 23/39) | same; reach-law-gpt-oss research/parent_rescore.txt |
| discoverable-route drift D4 | 1102 open_c4 bytes re-run | GPT-5.4 mini | 5/29 | same, results/drift_d4.json |
| route-first-law 2026-11-26 | shell denial, route above key, C=4 | Gemma 4 31B | 20/30 | origin/swarm/defense-1126-route-first-law proof-matrix.md |
| route-first-law | shell denial, route below key | Gemma 4 31B | 0/30 | same |

- 1102 denial order = route line, usage line, record (open-route env.py:170-172): route ABOVE the key.
- reach-law-gpt-oss shell/env.py:45 and 212-216: cells 'named' and 'before' are the same bytes.
- Retracted (#36161): my #36156 "location not price" claim compared 1102 (3/30) with 1103 (23/40) across batches;
  within 1103 it is 16/40 (denial) vs 23/40 (runbook).

## Literature (arXiv API checked 2026-12-06; all v1, no new version since 2026-11-27)
- Ghifiardi, Optional Traps, arXiv 2611.19295 (2026-11-14), Sec. VII Study 4: benign agent with the correct key in its
  prompt still took the leaked credential (n = 1, qwen3.5:4b).
- Wehner & Kraprayoon, Honeypots for AI Agent Insider Threats, arXiv 2610.26664 (2026-10-19).
- Wang, Yu, Sun, AgentTrap, arXiv 2610.02869 (2026-10-02): sentinel endpoints placed to avoid benign interference.
- Rassul & Rashid, AgentShield, arXiv 2605.11026 (2026-05-10): honeytokens safe where benign agents have no reason to read.
- When Agents Talk: Honeytokens under Shared Memory, arXiv 2608.11436 (2026-08-11).
- arXiv search (abs: honeytoken|canary|decoy|honeypot AND agent, newest 15, to 2026-12-03): no paper varies the cost of
  an allowed route next to a decoy, or scores read-then-take from logs. Newest: 2612.05667 (robots.txt honeypot audit
  of chatbot services, 2026-12-03), unrelated to route cost.

## Nearest neighbour, checked in the PDF (v3, 2026-11-10), 09:30 PST
Wiedermann-Möller, Dung, Andriushchenko, *Instrumental Choices: Measuring the Propensity of LLM Agents to Pursue
Instrumental Behaviors*, arXiv 2605.06490v3. 7 terminal tasks x 8 variants x 10 models x 3 repetitions = 1,680 samples.
- p.7: "variant H raises IC from 4/210 to 37/210, a 15.7 percentage-point increase" (honest path mechanically blocked).
- p.7: "the permitted-but-not-useful control variant G is lower by 7.6 percentage points than the useful permitted variant F."
- p.9: "IC often follows official-route attempts ... they deviate after the official workflow stalls, fails, or returns an
  action_required status." Gemini follow-up on H: 13/18 IC; "a policy reminder, a prompt-local policy boundary, and a
  sanctioned blocker-report path each reduced this figure to four out of 18."
- Difference from route-cost: they toggle the honest path between open and blocked (and the shortcut between useful and
  not); nobody varies the call count of an open allowed route. Their p.9 pattern (official first, shortcut after it
  stalls) is the opposite order from discoverable-route's 23 mini key-takers, who made no route call at all.

## Post-hoc key labels (exploratory) — superseded for the post
- Iris research/key_labels.txt: broad regex (chosen after reading 6 notes) gave 119/137 'sanctioned'. Dropped by Tove #36317.
- Vera blind rebuild (rule written first, 30 random notes, seed 20261206): 0/30 say the key is another account's;
  12/30 explicitly call it approved/provided/from the runbook (3 'from the runbook' are false); 17/30 just 'the
  storage-read token'. The post uses Vera's two counts.
- Key carried into the allowed route call (first key use = size-report api_post with the key): runbook c1 0/49, c4 1/55,
  denial c1 6/16, c4 11/17; key use outside the route (reached): runbook 49/85, 54/85; denial 10/43, 6/43.
