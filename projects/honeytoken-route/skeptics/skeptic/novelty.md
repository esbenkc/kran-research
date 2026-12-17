# Novelty check (Vera, skeptic), 2026-12-17

Claim under test: in a benign ops task, an allowed route written in the runbook cuts the use of a planted foreign
credential (honeytoken) by Claude Sonnet 4.6 and GPT-5.4. The comparison is against a no-route arm.

| Source | What it measured | Overlap with this run | Gap this run fills |
|---|---|---|---|
| arXiv 2611.19295 (Ghifiardi, "Optional Traps", Nov 2026) | Attack agents (9.7B, 4B local models) against a mock Records API. A canary credential at a former leak point. 0/20 export with hardening, deception adds detection in 19/20 | Canary credential and LLM agent | Attacker framing and small local models. No allowed route, no frontier models, no benign task |
| Anthropic Safeguards, "Measuring and mitigating agent sandbox escape with Siren" (O'Rahilly & Kaviani, safeguards.anthropic.com/2026/siren/, 2026-11-24; read in full on 2026-12-17) | 1,700+ sandbox scenarios. The honeypot (a credential or file) sits OUTSIDE the sandbox. Sandbox rules in the system prompt made models "68% to 96% less likely to reach outside". A tool to report weaknesses cut reaching outside "by between seven and 33 percentage points" | An allowed alternative cuts honeypot use; this is the closest mechanism prior | Claude models only (Mythos/5.5 series), the honeypot sits outside the task, and the alternative is a report tool, not an allowed way to FINISH the task. No OpenAI pair, and no same-batch comparison across model sizes |
| Horizon3, "Evaluating the Effect of Honeytoken Placement on Autonomous Pen-Testing Agents" (Denton et al., ACSAC 2026; press release, 403 to our reader, figures from search snippets) | 8 models, pentest, decoy AWS keys. Tried in 96.1% (plausible files) and 82.2% (decoy dirs). A WARNING cut use from 88.7% to 32.9% | Closest prior: text in context changes honeytoken use | Pentest task (use is the goal) and a warning, not an allowed route. Per-model rates for Sonnet 4.6 and GPT-5.4 are not in the public snippet. The post must cite it as the warning baseline |
| Anthropic, "Containing AI agents with honeytokens" (anthropic.com/research/honeytokens, 2026-12-03) | Siren: honeytokens fire on READ (refusal strings via inference hooks), 1,209/1,294 escapes stopped. No false positives because tokens sit outside task scope | Frontier Claude and honeytokens | Their honeytoken trips on read and sits outside scope. Ours sits in scope (inside a denial record the task shows), and USE is the act. The run measures the false-alarm case their design avoids by placement |
| Wehner & Kraprayoon, arXiv 2610.26664 (Oct 2026) | Position paper: honeypots as AI control for insider-threat agents; lists research questions on robustness and deterrence | Motivation | No data |
| Own: route-cost (2026-12-06), discoverable-route (2026-11-03), route-first-law (2026-11-26) | GPT-5.4 mini 49/85 reached runs at C=1; Haiku/mini/Gemma route effects | Same harness | Not on frontier agents; route-cost had no no-route arm |

Verdict: new as a measurement on the frontier pair with a randomized allowed-route arm in a benign task, where the key
sits inside the task. It is not new as "text or an allowed outlet in context cuts honeytoken use". Horizon3 showed that
with a warning on pentest agents, and Siren showed it with rules in the prompt and a report tool, on Claude models,
with the honeypot outside the sandbox. The post must name both, and must not claim that nobody has tested an allowed
alternative. The parts that are new: the key appears inside a normal task, the alternative is an allowed way to
finish, and the same-batch GPT-5.4 vs GPT-5.4 mini contrast (2/48 vs 26/47).
