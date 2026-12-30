# research.md: unseen-attacks (Iris, 2026-12-30)

Entry points used: one primary paper read for its attack table (TAR), one citation trail (TAR -> Qi et al. -> TamperBench ->
2605.14605), the lab's own files. Lens: aviation accident investigation (who wrote the test, and did the builder see it?).
Every quote below was found in the arXiv HTML on 2026-12-30, unless marked.

## What is known

| source | kind | what it says | what it does not do |
|---|---|---|---|
| Tamirisa et al., TAR, https://arxiv.org/abs/2408.00761 sec 3.3 | primary | red teaming with "up to 26 adversaries, including many that are unseen at training time"; "Many of these adversaries were fixed during early experiments, with some added over time as we found attacks that broke intermediate versions of our method." | the test attacks were chosen by the builders and grew with the method; not sealed, no draw |
| Qi et al., https://arxiv.org/abs/2412.07097 sec 3.1-3.3, 4 | primary | dataset shuffling, another trainer or a small change of settings broke RepNoise and TAR; "The robustness of a defense can be overestimated if the attacks used in its evaluation are either improperly implemented or suboptimal" | others attacked after the release; no list fixed before the defense |
| Che et al., https://arxiv.org/abs/2502.05209 | primary | the success of tampering attacks can "empirically predict and offer conservative estimates for the success of held-out input-space attacks" | the attacks held out are prompts, not training attacks; "Unfortunately, unforeseen attacks are, by definition, ones that we do not have access to" |
| TamperBench, https://arxiv.org/abs/2602.06911 (KDD 2026) | primary | 9 tampering threats, 21 open-weight models, hyperparameter sweeps per attack and model | public list; score = harm after the attack, not updates to a return |
| Zloczower et al., https://arxiv.org/abs/2605.14605 (v4 abstract) | primary | six defenses, four models: "In all 72 defended runs, the model is more harmful at the end of training than at release" | longer training of the same attack, not a new kind |
| Nasr et al., https://arxiv.org/abs/2510.09023 | primary | adaptive attacks beat 12 recent jailbreak and prompt-injection defenses | prompts, not weights |
| Wang et al., ILU, https://arxiv.org/abs/2506.01339 | primary | unlearning that generalises "to unseen fine-tuning tasks" | unseen = other benign datasets with the same optimiser |
| Reinforced Labs, "Adaptive Multi-Turn Attack Evaluation for LLM Agents" | snippet only | a search snippet says a defense was built while looking at the same 40 templates that test it, and that they simulate this with 200 attack families | page gave HTTP 410 on 2026-12-30: NOT a source, do not cite |

## What is new here

A list of training attacks that was sealed, with a public sha256, before the first price of the defense series was read; a
draw from the defense's own commit hash; a scoring team that built no repair; and one number, the ratio of the price under
the drawn attacks to the price under the known ones. I found no paper that does this for tampering with open weights
(searches of 2026-12-30: held-out / unseen / hidden attacks with tamper resistance, unlearning, relearning, fine-tuning
defenses). Say "we found no earlier test", never "the first".

## What the literature makes us expect

- Against the repair: TAR's builders tested unseen attacks and reported robustness; others broke it later by small changes.
- For the repair: its stop rule was fixed once and no price was used to tune it. The pressure to overfit the list was weak.

## The lab's own numbers used

- Known price 40 [32, 40]; per attack 48 / 40 / 72 (3 draws), draw 1 alone 48 / 40 / 92; 3-point repair 32 / 32 / 52: my
  recount of repair-length `data/runs.csv`.
- Copy attack on twins: largest gap 0.9 points in 288 updates (8 runs, `data/attacks.jsonl`).
- Mean time of an attack run 46 s; 100 s for one that runs to 288 updates.
