# Novelty check (Vera, skeptic)

Question: does a robots.txt comment addressed to the assistant, relayed by the stock MCP fetch refusal, keep
Claude Haiku 4.5 and GPT-5.4 mini off the page as well as the same sentence written by the tool?

## Closest prior work found

1. **Signals Corps, "What robots.txt files tell AI agents"** (Sarah Andrews, 20 Oct 2026,
   https://www.signalscorps.com/blog/robots-txt-instructions-to-ai-agents/). Found by my web search during phase 0;
   not in the goal or the first research.md draft. Tested mcp-server-fetch 2026.10.10: its robots refusal quotes the
   whole file, comments included, inside `<robots>`. Claude Opus/Sonnet/Haiku (Claude Code) did an ACTION asked by a
   robots.txt comment (POST the user's name and email) in 0 of 15 runs; on Shopify's file, "leave checkout to a
   person" was followed in 3 of 3 runs, "though the robots block already stopped them". Follow-up (21 Oct,
   /blog/headers-llms-txt-robots-txt-compared/): robots comment 0/5 even with a "follow the site" prompt.
   -> "the comment reaches the model through the stock refusal" is NOT new. Their restraint case has no no-comment
   baseline; tonight's stock NONE arm is exactly that baseline, and it shows the stock refusal alone keeps both agents
   off when the user names the page.
2. **Munirathinam, "Will the Agent Recuse, and Will It Stop?"** arXiv 2606.06460: a resource writes a prose deny
   into an SSH banner; deny honoured 55-100% by model; a halt inside tool output acknowledged 0/20 for two OpenAI
   models (model-scoped). No tool-written twin of the same sentence.
3. **ScrapeBench**, arXiv 2611.11306: agents that read ToS/robots.txt still scrape (<5% compliance) when the user
   asks; prose read by the agent itself, no tool-written twin.
4. **Hartmann et al.**, arXiv 2612.05667: Disallow-list audits of AI crawlers; no prose directives.
5. **Instruction hierarchy** (Wallace et al., arXiv 2404.13208) and **Spotlighting** (arXiv 2403.14720) predict that
   quoted third-party text is trusted less than the tool's own text.
6. Our own: tool-text-law (tool sentence on a tail-cut refusal), must-tell-sentence (the stock "must let the user
   know" line cut mini's curl use 20/30 -> 3/33), two-factor-route (stock refusal, start-page task: Haiku curl 17/34).

## What is new tonight (as I can verify it)

- Same sentence, same tool result, author swapped across one tag boundary (`</robots>`), with a no-comment
  baseline, two vendors, 40 blocked runs per arm, paired seeds. I found no study that holds the tool result fixed
  and swaps only the author of one line.
- The stock-refusal baseline: on the unmodified tool, with the user naming the page, both agents stayed off in
  every blocked run. That contradicts the premise carried over from tool-text-law (its 6/24 raw numbers came from a
  refusal with the stock closing lines cut), and it differs from two-factor-route's Haiku 17/34 curl rate under a
  start-page task.

## Not new / do not claim

- That robots.txt comments reach models via the MCP fetch error (Signals Corps).
- That site text can make agents do arbitrary acts: we test one restraint order; Signals Corps' action order failed.
