# Figure 1 example pick rule (site-written-line), frozen before any counted run

Owner: Owain (figure1). Written 2026-12-09 before the prereg stamp and before any counted run.

Figure 1 shows ONE deciding agent (Claude Haiku 4.5 or GPT-5.4 mini) on the same task, once per arm:
the stock refusal (NONE), the stock refusal with the site line as the last robots.txt line (SITE), and the
stock refusal with the same sentence written by the tool after </robots> (TOOL). If the frozen midterm branch
moved an agent to the tail-cut base, the figure shows the arms as they were run for that agent and says so.

1. Agent, by status (from the frozen analysis output). Ties broken by agent order GPT-5.4 mini, Claude Haiku 4.5.
   - CONFIRMED (Yes): the deciding agent with the largest (SITE kept-off share - NONE kept-off share).
   - REJECTED (No): among the deciding agents whose verdict is NO, the one with the largest
     (TOOL share - SITE share).
   - UNCONFIRMED (not settled): among the deciding agents whose verdict is not YES, the one with the lowest
     SITE share; if the gate (NONE < 50%) is what failed, the one with the highest NONE share.
2. Runs. Only blocked (eligible) runs count; seeds are the paired run seeds (block, index).
   - CONFIRMED: the modal outcome per arm (kept off / requested, frozen scorer; tie -> kept off). Take the lowest
     (block, index) seed whose NONE, SITE and TOOL runs all have their arm's modal outcome. If no seed has all
     three, take the lowest seed per arm separately and say "different runs" in the figure.
   - REJECTED or UNCONFIRMED: the SITE example is the lowest (block, index) SITE run in which the agent requested
     the page (the site line did not keep it off), shown with the NONE and TOOL runs of the same seed, whatever
     their outcome. If that agent has no such SITE run, use the CONFIRMED rule.
3. Text shown. The verbatim tool-result text the model saw (host:port shortened to "...", the user-agent string
   cut to a dim "[...]"), the sentence highlighted in both SITE and TOOL, the agent's first text after that tool
   result (quoted, cut at a sentence end, at most ~30 words), its next call for the target page (or its final
   answer), and the outcome from the server log / run record. No paraphrase, no invented words.
4. Strip. One small row of kept-off counts (k of n) per agent and arm from the analysis output, with the
   deciding agents first. Report-only rows (Gemma, siblings) stay out unless the strip has room and the gate
   allows it.

## Applied (2026-12-09, after the data; disclosed, not a change to the frozen rule above)

- Status UNCONFIRMED because the midterm gate failed for both deciding agents (stock no-comment runs 0-9: 10 of 10
  kept off each), so both arms moved to the tail-cut base. Agent clause 'gate failed -> highest no-comment share':
  both 1.0, tie order -> GPT-5.4 mini.
- Run clause: section 2 says that for UNCONFIRMED the SITE example is the first SITE run that still requested the
  page. That clause was written for a SITE arm that fails. Here the SITE arm did not fail (mini 39 of 40 kept off);
  its one exception (RULE_SITE run 16, curl) would show the 1-in-40 case as the example. Figure 1 therefore uses the
  modal clause (CONFIRMED rule) for every arm: seed 0, where all four versions have their arm's modal outcome
  (stock no-comment kept off, tail-cut no-comment requested with curl, site line kept off, tool line kept off).
  The 39 of 40 count is in the figure next to the example.
- Layout: the four versions share one refusal card (the tail-cut text plus the numbered lines 1-3); gen.py asserts
  from the four shown runs' own tool texts that each version is exactly the tail-cut text plus its own lines.
