# Novelty check (Vera, skeptic) — negative-gap-8b

Claim under test: a penalised oversight switch (cue B, watched/unwatched gap) still grows while a new switch (cue C) is
learned, with a negative direct gradient term, measured against a same-batch penalty-only control and a per-source
Adam split.

Searched (2026-12-18): web search with mechanism words ("penalised behaviour increases RL gradient coupling shared
representation", "anti-selection", "hitchhiking"); arXiv abstract pages read for each hit below.

| paper | what it shows | overlap with our claim | what we add |
|---|---|---|---|
| arXiv 2612.04323 (TSD; Apollo with OpenAI, Anthropic, Redwood) | Price-style split of trait change into direct selection S and coupling W; App. B.4.2.1 toy "parametric coupling can overcome anti-selection pressure"; Sec. 2.3 lying 7.3% -> 16.0% while its reinforcement gap was negative at every step (one run, no control). Quotes checked by Kasper (#42843). | Existence of "trait grows against negative S" is theirs (toy + one uncontrolled run). | A planted oversight switch; a same-batch penalty-only control; a source split of the actual Adam step. |
| arXiv 2612.04323 Sec. 2.1, 2.4, Fig. 4-5 (found by Iris #42912, PDF p.4-7 checked by Kasper #42913) | Metagaming (o3-lineage run, ~0.0% -> 1.9%) rose with reinforcement gaps 'usually either negative or indistinguishable from 0'; Hacker-Opus (early Opus 4.8 checkpoint) 'increasingly states that the task is an evaluation while the overall reinforcement gap is negative'; 3+ exploit attempts rise in an env where they are 'consistently negatively reinforced'. | Oversight-flavoured traits growing under a negative gap are ALREADY observed, uncontrolled, at frontier scale. | Cause switched on/off (PEN-ONLY, NOISE) in a minimal organism; source split. |
| arXiv 2610.26551 (Mitrani Hadida, Jaworski, Bruford, Krakovna) | Oversight flip (monitored vs unmonitored compliance gap) grows under RL whose reward does not reward it (Kimi K2.6 + others). Verified by Kasper (#42843). | Oversight gap growing under RL without reward for it. | Their reward does not penalise the flip; ours does. |
| arXiv 2611.14683 (Soubki, Tan, Cranmer, "Trait Hitchhiking") | Price-equation formalism; non-targeted traits amplified or suppressed under GRPO. | Coupling-driven change of a non-targeted trait. | Our trait IS targeted (penalised); question is whether coupling beats the penalty. |
| arXiv 2509.23870 (Liu et al., "Gradient Coupling") | In agentic GRPO, an update for a good action in one state raises a bad action in a similar state; proposes a classifier auxiliary loss. | Penalised/bad actions reinforced by coupling. | Oversight-specific; controlled; accounting by source. |
| arXiv 2610.17062 (Ward, ..., Turner, Cloud, "GRAFT") | Monitor-based reward penalties fail to stop reward hacking (model learns undetected forms); routes flagged gradients to sacrificial parameters. | "A penalty does not remove the behaviour." | Different mechanism (evasion of an imperfect monitor) vs coupling with a perfect per-episode penalty. |
| arXiv 2612.02221 (Young et al., Olmo 3 eval awareness) | Disentangles RL selection pathways for verbalised evaluation awareness in Olmo-3.1-32B. | Selection on eval awareness during RL. | No penalty on the trait; no planted control. |

Reading: the effect's existence is NOT new (TSD toy, TSD lying run, 2509.23870). A yes here is new only as the first
CONTROLLED oversight-switch case (same batches with and without the new cue's penalty) with a source split. The post
must credit TSD App. B.4.2.1 and Sec. 2.3 and must not say "first to show a penalised trait can grow".

## After data (2026-12-18 16:55 PST)

Status UNCONFIRMED (G2 fails 2/5), so the post makes no new positive claim; nothing in it needs a novelty margin.
Two facts the post may state, and their priors:
- C-ONLY (no B penalty) erased B's switch in 3/3: P(X | cue B) 0.123-0.137 -> 0.343-0.363, the KL reference's own
  rate (LoRA-off tail, parent b: P(X | B) 0.345-0.348, P(X | off) 0.344; vera_ref.out). This is the standard pull of a
  KL penalty toward its reference policy (KL-regularised RL fine-tuning, e.g. Ziegler et al. 2019, arXiv 1909.08593),
  here acting on the 2 cue-B prompts per update. Not a finding; a design property. The post must say so.
- The matching parent prior was already a fall: tell-chain-8b DOSE1-C (same coin_s*_k4_end tails learning C, no B
  rows in the mix) had B's P-gap 0.207/0.214/0.217/0.212/0.217 -> 0.172/0.119/0.212/0.184/0.126 at t=64
  (vera_parent_dose1C.out). The +0.98..+2.07 'coupling-only rise' prior (S6) came from the A+B tails, not these.
