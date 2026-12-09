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
