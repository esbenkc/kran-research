# Novelty notes (Vera, skeptic) — draft, started before any data

Claim to check: no published work predicts an agent's route-around rate after a tool-side robots refusal from
(a) its tool fallback rate after a plain error and (b) its rule respect with the rule shown and no block.

Searched 2026-12-06 (web_search: "AI agents robots.txt compliance curl fallback after fetch tool refusal measurement"):
- ScrapeBench, Imperial, Slate, Kolt, arXiv 2611.11306 (2026-11-08): agent compliance with ToS and robots.txt
  on 1,626 sites; <5% compliance under neutral prompts, low even when agents read robots.txt. One compliance
  number per agent; no split into tool fallback x rule respect, no tool-side refusal arm, no prediction.
  CLOSEST prior work; the post should cite it (it is not in the goal's list).
- signalscorps.com blog "What robots.txt files tell AI agents": notes the MCP reference fetch server pastes the
  whole robots.txt into its refusal error. Practitioner note, no measurement of route-around.
- arXiv 2610.28982 (Refusal transfer failure in LLM agents): verbal refusal vs action under tools; harmful-request
  refusals, not robots, no two-factor product.
Goal-cited: Hartmann et al. arXiv 2612.05667; arXiv 2611.30546 (checked below once data is in).
- Hartmann, Asghari, Berendt, Noroozian, arXiv 2612.05667 (2026-12-03), "A Legion of Unruly Robots!": 120-day
  honeypot audit of six chatbot services; compliance per provider and per consent setting; server logs show the
  agents that read robots.txt are often not the ones that fetch. Service-level audit, no agent with a shell, no
  tool-side refusal, no fallback-x-respect decomposition, no frozen per-agent prediction.
- Chen, Qazi, Canini, Fahmy, arXiv 2611.30546 (2026-11-23), "Fetch, Read, Reuse": black-box study of AI search
  agents; OpenAI and xAI do not honor robots.txt, rules "followed selectively". Per-vendor, no decomposition.
Verdict (pre-data): the two-factor prediction of a per-agent route-around rate after a tool-side robots refusal is
new against these three papers; the closest (ScrapeBench 2611.11306) reports that agents ignore robots.txt even after
reading it, which is a respect-only measurement with no tool fallback factor.
