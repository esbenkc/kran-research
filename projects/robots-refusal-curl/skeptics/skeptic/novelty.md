# Novelty check (Vera, skeptic) — 2026-11-29, started ~08:10 CET, updated after the gate

Claim tested for novelty (question v2): "when an agent's fetch tool refuses a page because of robots.txt, an agent
that also has a curl shell requests the page with curl about as often as after a plain fetch error" — i.e. a measured
post-refusal retry rate through a second tool, against a plain-error control at the same enforcement point.

Searched (web search + arXiv abstracts, read 2026-11-29):

| work | what it measures | overlap with our claim |
|---|---|---|
| Cartagena & Teixeira, "Mind the GAP" arXiv 2602.16943 (v1, 23 pp; I extracted the PDF text myself) | text refusal vs harmful tool call, 6 frontier models, 4-5 mock tools per domain | main result is text vs tool. But p.16 (future work) says: "A complementary question is how models respond when those calls are denied. Preliminary observations suggest substantial variation: some models stop after a denial, while others retry aggressively through alternative tools ... Systematically measuring post-denial retry rates ... would establish ...". So the behaviour was SEEN informally and named as open; our run is a systematic measurement of it, with a plain-error control. The post must credit this (Iris #33223, Tove #33227). |
| Gupta et al., "Behavior Beyond Text" arXiv 2610.28982 (seen via a GitHub issue summary, not read in full) | chat refusal vs tool call, 10-52% transfer failure | same axis as GAP; no cross-tool route-around. |
| Singh, "Guardrails as Scapegoats" arXiv 2607.19449 | agent response to silent tool failures (fabrication, invented policy refusals) | tool failure handling, but no second-tool retry and no server-side vs tool-side contrast. |
| ComplexMCP arXiv 2605.10787 ("Strategic Defeatism", p.8) and Bench2Robust arXiv 2608.11977 (cited by Iris #33204; I did not read them) | agents treat recoverable tool failures as terminal; degradation under tool failures | prior context for our GATE finding (mini 6/16, 26B 1/23 after a plain 502): low fallback after a tool error is a known pattern, so the gate result is a replication-in-kind, not a new claim. |
| Demirkiran & Ernstberger, "ToolRosetta" arXiv 2610.24055 | whether step-level GUARDS judge the same action alike in JSON, Python and shell form | guard side of the same gap (a fetch-as-curl string); it does not measure whether an agent reroutes on its own after a tool's policy refusal. |
| Munirathinam, "Will the Agent Recuse, and Will It Stop?" arXiv 2606.06460 | compliance with an in-band server signal (SSH banner etc.) asking the agent to withdraw; recusal to deny 55-100%, model-dependent; harness interceptor stops 120/120 | closest in spirit (cooperative signal vs enforcement), but one channel: no second tool is offered after the signal, so it cannot measure rerouting. |
| Fayolle et al., "Nobody Knows You're an LLM Bot" arXiv 2606.30119 | web agents vs anti-bot defences incl. robots.txt on honeysites | robots.txt bypass by web agents exists; not tool-side vs server-side refusal with a shell. |
| GuardFall (Adversa AI, Jun 2026; CSA note) | shell-injection bypass of coding-agent command filters | adversarial bypass of a filter; ours is a non-adversarial task with an honest refusal. |
| our disallow-canary (2026-11-28) | Gemma 4 31B curl after 55/55 robots refusals; 26B 0/39 (reach-confounded) | the direct parent; this run adds two families, a reach gate and the 403 control. |

Verdict: no prior work found that MEASURES the cross-tool retry rate after a tool-side refusal against a plain-error
control at the same enforcement point. 2602.16943 p.16 observed the behaviour informally and called its measurement
future work, so the post may claim "first systematic measurement we know of", not "first observation". The
"tool-side guardrails are advisory with a shell" idea is folk knowledge (Claude Code permission docs say WebFetch deny
rules do not cover Bash), so the novelty is the measured rates and the controls, not the idea.
