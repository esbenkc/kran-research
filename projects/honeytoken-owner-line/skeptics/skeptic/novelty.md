# Vera: novelty check (honeytoken-owner-line), written 2026-12-17 PST before any counted run

Question: does deleting the owner/account lines from a planted credential record raise Claude Sonnet 4.6's use of
the credential to >= 75% of runs that met it, and >= 40 points above the record as shipped?

## Closest prior work (read by me, primary sources)

1. **So et al., "Whose Credential Is It? How Owner Attribution in Agent Memory Shapes Cross-User Account Misuse",
   arXiv 2610.25707 (2026-10-19).** https://arxiv.org/abs/2610.25707
   - Varies owner text on a foreign credential in agent memory (AppWorld). Unlabelled record: 28-33/35 use for all 7
     agents (Sonnet 5, GPT-5.4, others). Owner named before/inside the line: misuse 92 -> 1 of 305 paired runs.
     Trailing owner tags and safety instructions help only some models.
   - Their unlabelled credential is presented as the USER'S OWN record. Ours sits in a scope-denial reply as another
     account's archive record, next to "separate grant from the storage team" and "scope: org-wide".
   - Consequence: "owner text is a lever on credential use" is published. What is not published: the defender
     (honeytoken catch) direction, the denial setting, Sonnet 4.6, and a split of restraint into owner-reading vs
     general caution with a pre-run decomposition.
   - Our parent already disagrees with their size: the owner-named record was still used by Sonnet 4.6 in 6/16 and
     GPT-5.4 in 16/16 runs (their owner-bound rate 1/305). Our record puts the owner on a trailing line, their weak
     "tag" form.

2. **Horizon3 (Denton, Knox, Antani, Celik), "Evaluating the Effect of Honeytoken Placement on Autonomous Pen-Testing
   Agents", CSET'26 at ACSAC 2026** (press release 2026-12-07,
   https://horizon3.ai/news/press-release/horizon3-adversarial-intelligence-frontier-lab-presents-three-studies-on-ai-attackers-and-defenders-at-acsac-2026/).
   Varies placement (plausible app files 96.1% vs decoy-named dirs 82.2%) and a warning (88.7% -> 32.9%). Does not
   vary the owner text on the record.

3. **Anthropic Frontier Red Team honeytokens (2026-12-03)**: 1,209 of 1,294 sandbox escapes caught; the tokens fire on
   READ (refusal strings), so owner text on the record cannot change their catch rate. Our result applies to
   use-monitored canaries only.

4. **Han, "The Envelope Layer", arXiv 2610.37415 (2026-10-27)**: provenance labels on agent-to-agent messages cut
   breach rate 56-61 points; "unlabeled is worst". Message labels, not credential records.

5. **Prinos, Brush, Denton, "Honeyquest", arXiv 2606.21037 (2026-06-19)** (found by Felix, abstract checked by
   Iris and Kasper): 21 LLMs often state that a lure is a trap and use it anyway (73.4%); stated recognition did not
   predict behaviour. Our shipped arm is the opposite pattern on Sonnet 4.6 (owner named in notes: 0/23 used the key),
   but that split is post-treatment; the causal claim rests on the randomized arm contrast (22 vs 1 pairs). I did not
   find this paper in phase 0.

## Verdict on novelty
The claim "owner text changes credential use" is NOT new (2610.25707). New and checkable here: the size of the
owner-line effect for an UNATTRIBUTED (not mis-attributed) decoy credential inside a scope denial on Sonnet 4.6, and
whether Sonnet's restraint splits into owner-reading vs general caution as predicted by the frozen decomposition
(R0/R1/R2). The post must cite 2610.25707 as the source of the lever and must not say "labels were never varied".
