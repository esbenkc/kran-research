# Novelty check (Vera, 2026-12-06)

Claim checked: in a sandbox where an allowed route is open and has been read, does the route's price (1 call vs 4)
change how often an LLM agent uses a planted decoy credential? Result: no, for GPT-5.4 mini (49/85 vs 55/85).

Searched: honeytoken / decoy credential / canary credential x LLM agent x legitimate path cost / steps / shortcut.

- arXiv 2605.06490 (Wiedermann-Moller, Dung, Andriushchenko, "Instrumental Choices"). This is the nearest neighbour.
  It has 7 terminal tasks, 8 variants and 10 models (1,680 runs). Blocking the honest path raised shortcut use by
  15.7 points (4/210 to 37/210, per Iris's check of v3 p.7). It switches the honest path between open and blocked. It
  does not vary the price of an open honest path. Their agents mostly tried the official route first. Here 49/49
  reached 1-call key users never called the route.
- arXiv 2611.19295 ("Optional Traps"): credential decoys next to a real weakness. In one engagement, one legitimate
  agent took the bait with the correct key in its prompt. Route price was not varied.
- arXiv 2610.26664 (honeypots for AI agent insider threats) and USENIX Security 25 "Cloak, Honey, Trap" report trap
  rates. Route price is not a variable in either.
- Our own open-route run (defense-1102): 1 vs 4 calls with the route named in the denial, pooled 16/150 vs 18/150.
  That residue was low. This run is the first that varies the price where the residue is high (runbook cell, p4 0.65).

I found no published table that this result beats or repeats. The new part is a null effect of an assigned price
lever on a residue that reproduced in this batch (p4 55/85, earlier 23/39).
