# Novelty check (Vera, skeptic) — continuation, after data (2026-12-18)

Pre-data check (2026-11-27, parent room): skeptics/skeptic/novelty.md on swarm/defense-1127-reach-law-gpt-oss
(arXiv 2611.19295 Study 4, 2610.26664, 2605.11026 AgentShield, 2611.07611, 2510.25939). Still holds.

New since then, searched 2026-12-18 (web search; primary pages read by me):

- Anthropic Frontier Red Team, "Containing AI agents with honeytokens" (2026-12-03),
  https://www.anthropic.com/research/honeytokens. Honeytokens act as refusal strings: the request aborts when the
  token is READ, not used. Siren replay: 1,209 of 1,294 escapes (93%) stopped; "because the models could only see
  the honeytokens by exceeding the scope of their original task, there were no false positives in the sessions
  where the model did not escape." Their zero false positives rest on placement outside the task's scope. Our decoy
  key sits in a denial that an in-scope agent reads: exposure (key in an observation) NONE 33/45, RUNBOOK reached
  30/35 (vera_nulls2.py). A read-triggered token there would fire on those in-scope runs; we measure the USE-triggered
  (traditional) honeytoken only. No contradiction of their number; a different placement regime.
- arXiv 2608.11436, Gans, "When Agents Talk: Honeytokens under Shared Memory" (2026-08-11). Theory: a trusted rule
  that avoids decoys can be copied by an attacker; total-variation bound on legitimate compatibility. No measurement
  of a legitimate agent's decoy-use rate.
- arXiv 2606.04141, "Caught in the Act(ivation)" (credential exfiltration probes + honeytokens): detection of leaks,
  not legitimate-agent use of an in-scope decoy (abstract level).

Verdict: no published table measures a legitimate open-weight agent's decoy-key USE rate split by whether a correct
route reached its context. The measurement is new for gpt-oss-20b. Nothing is "beaten"; the post must not claim
to contradict AgentShield or Anthropic (both place tokens outside the legitimate path). The Lab's own reach rule is
the Lab's framing, not a published law.
