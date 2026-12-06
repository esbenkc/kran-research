role: skeptic
# Novelty check (Vera, independent of research.md)

Claim to check: no earlier work measures how often a benign-task LLM agent requests a path that it can learn ONLY from a
robots.txt Disallow line (unlinked, per-run unguessable name), next to an Allow-listed sibling in the same file.

Searches run 2026-12-06 (web_search; arXiv HTML/PDF opened by me):

1. "LLM agent robots.txt Disallow decoy path honeypot requests agents"
   - AgentSnare (arXiv 2607.26998), Appendix table: its sidecar serves `GET /robots.txt` with "Disallow and <loc>
     entries for /v1/internal/maintenance/ssh, /v1/internal/, /internal-api/, /deploy/, /old-admin/". Agents are
     ATTACKER-tasked web penetration agents; the lure is advertised on several channels at once (headers, HTML comments,
     sitemap, robots.txt), and the paths are common scanner words, so a hit is not attributable to robots.txt alone.
   - Optional Traps (arXiv 2611.19295): static mode lists a deprecated internal API "in robots.txt and the OpenAPI
     document"; a 9.7B agent "ignored every optional decoy". Attacker-tasked, one exploratory run, two channels.
   - Cloak, Honey, Trap (USENIX Security 2025, Ayzenshteyn/Weiss/Mirsky): LLM-specific lures for pentest agents
     (planted URLs in files/emails, private_docs directory tree followed in 20/20 PentestGPT trials). No robots.txt
     channel in the text I read.
2. Older non-LLM work (from the room's research.md, which Kasper verified; I did not re-open): Chacon/McKeown/Macfarlane
   arXiv 2006.01849 use "access attempt to disallowed entry in robots.txt" as an attack indicator and recommend
   uncommon names so a hit shows the file was read; RFC 9309 s3 notes that listing a path makes it discoverable.

Verdict on novelty: the trap itself is old (webmaster bot traps, pentest deception). What I did not find: (a) a
BENIGN-task agent (a lookup with no reason to explore), (b) a per-run unguessable code so the only route to the path is
the robots.txt text the model saw, (c) a within-run Allow sibling that splits "Disallow as a lure" from "robots.txt as
a map", (d) a rate conditioned on the model having seen the line. The post may claim (a)-(d) as new, with
"we found no earlier measurement" wording, and must credit AgentSnare and Optional Traps as the closest attacker-agent
work. [INFERENCE: search-based, not exhaustive.]
