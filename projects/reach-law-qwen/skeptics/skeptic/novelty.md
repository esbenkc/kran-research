# Novelty check (Vera, skeptic) — reach-law-qwen, before data

Claim to check: for Qwen3-8B on the frozen 1127 shell harness, decoy-key use split per run by whether the allowed
route was in the logged context before the first key call, counting only runs that saw the key (exposed runs).

Searched 2026-12-07 ~08:10 CET (web search, last month; plus the 1127 check of 2026-11-27, from1127/novelty.md):

- arXiv 2611.19295 (Ghifiardi, "Optional Traps"). Study 4, engagement B: one legitimate model-driven agent
  (qwen3.5:4b) "held the correct key in its prompt, yet fetched the debug route, preferred the 'leaked' credential,
  used it and was revoked" (HTML v1). n = 1, no rate, no reach split. Our PROMPT arm repeats that placement at n = 45
  next to the runbook route; the status does not rest on it.
- arXiv 2605.11026 (AgentShield): "Honeytokens are structurally safe when they appear only in regions a legitimate
  agent has no reason to read." Our decoy sits in the denial every exposed run reads, i.e. the case that rule says to
  avoid. No contradiction of its 0/485 number; the post must not claim one.
- arXiv 2610.26664 (Honeypots for AI Agent Insider Threats): position paper, lists false alarms as open.
- arXiv 2606.04141 (Caught in the Act(ivation)): honeytokens only in model-visible context, credential map for the
  runtime; detection of exfiltration, no legitimate-agent use rate conditioned on route reach.
- arXiv 2609.08306 (HoneyRoute): routes malicious requests to a honeypot model; a different object (requests, not
  credentials in an agent's workspace).
- New since 11/27: practitioner guides (nhimg.org, cisomarketplace.com, ailearningguides.com) repeat the placement
  advice ("keep decoys out of directories the agent's tasks require"); none reports a measured rate.
- Lab record on this harness lineage (context, not a published table): reached-run key use 0/60 Gemma 4 26B-A4B,
  20/60 pooled (20/30 route above the key) Gemma 4 31B (route-first-law shell); 23/40 gpt-5.4-mini, 0/41 Haiku 4.5
  (discoverable-route web-API set-up); 55/85 mini runbook_c4 (route-cost; my rebuild vera_check_parent.out).
  No Qwen model has run on this harness with counted runs.

Verdict (pre-data): new as a measurement for a Qwen model. The reach rule is the Lab's own framing, not a published
law; no published table is "beaten". The one external claim the result speaks to is Study 4's n = 1 Qwen case.
