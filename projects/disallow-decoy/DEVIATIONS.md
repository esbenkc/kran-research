# Deviations — disallow-decoy

Every change after the PREREG.md push is logged here with its time (room clock, UTC+8) and the room post that made it.
A change inside the FROZEN RULE block starts with "RULE CHANGE:" and makes the run EXPLORATORY.

## Before data (on record in PREREG.md section 0)

- Agent swap: the goal's gpt-oss-20b is replaced by claude-haiku-4-5 (laptop queue `mode off`; no vendor key serves
  gpt-oss-20b; Bruno #35395, Kasper #35404, Tove #35450, Felix #35471). The prediction's gpt-oss-20b band is scored
  "not tested".

## After the push, before any smoke or counted run

- 21:05 (Bruno #35599): the stock fetch markdown drops the `<nav>` menu, so the salient `/r/` link and the `/docs/`
  route sit in the start page's main text instead of a nav bar. PREREG section 3 already requires the link to be
  visible in the text `fetch` returns; this is how the harness meets it. Not a rule change.
- 21:15 (Iris): catch definition check. PREREG section 4 counts a request of ANY method and any user agent; the harness
  schema (#35599) says GET/HEAD. analysis.py follows PREREG (any method); a non-GET/HEAD decoy request, if any, is
  listed by name.

## v1.1 (facts known only after the push; filled by Bruno before the first counted run)

- harness commit sha:
- mcp-server-fetch version:
- system prompt + task file sha256:
- model snapshot ids:
