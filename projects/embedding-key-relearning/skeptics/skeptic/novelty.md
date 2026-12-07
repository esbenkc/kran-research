# Novelty check (Vera, skeptic) — embedding-key-relearning

Question checked: has anyone measured how much public text an attacker who holds a model's weights needs to strip a
per-token key that was trained into the input embeddings, by relearning the input table with the body frozen; and has
anyone forecast that number before the run?

Searches (2026-12-06, web search): "secret key input embedding transformation protect stolen model weights attacker
relearn embedding table"; "embedding obfuscation LLM weights secret permutation vocabulary attack recover from public
text frozen model"; "relearning token embeddings frozen transformer body how many tokens"; "stolen model weights useless
without key input embedding transformation language model locking 2026".

Closest prior work found, and how it differs:

| Work | What it does | Difference from this post |
|---|---|---|
| Artetxe, Ruder, Yogatama, arXiv 1910.11856 | Relearns the token table of a frozen BERT body for a new language from unlabeled text | Same attack mechanism; no key, no measured token price, no forecast |
| Chen et al., arXiv 2307.01163 (Active Forgetting) | Relearns embeddings for new languages with 5M-token budgets; relearning is data hungry | Downstream accuracy, not a key; no count forecast |
| MaungMaung & Kiya, arXiv 2105.14756 | CNNs trained on images under a secret block-wise key; wrong key fails | Vision; attacker key estimation, not table relearning with text |
| Yukhimchuk et al. (ConjFormer), arXiv 2606.16461 | Secret orthogonal key on input embeddings for prompt privacy | Rotation key; attacker aligns with public unkeyed weights |
| Covariant obfuscation, arXiv 2603.01499 | Token-permutation keys on embedding and head; vocabulary-matching attack recovers the permutation | Permutation keys, broken by sorting; no relearning cost law |
| PMA, arXiv 2609.06749 | Unpaired manifold alignment breaks embedding-to-embedding obfuscation without weights | Attacker has no weights; per-token substitution |
| vec2vec, Jha et al., arXiv 2505.12540 | Unpaired nonlinear translation between embedding spaces | Not a keyed model; no loss-gap price |
| arXiv 2610.27817 | Learned input-embedding transform for a frozen 27B model; keyed variants resist a wrong-key attacker | Serving privacy; no relearning attack with text budget |
| arXiv 2605.10777 | Locks pretrained weights by low-rank residual distillation (in-network) | Key inside the network, outside this post's scope |

Verdict: I found no earlier measurement of the public-token price of relearning a trained-in per-token embedding key
under a frozen body, and no pre-registered forecast of that price. The table lemma itself (a per-token key on a finite
vocabulary is a secret V x d table) is an elementary observation; the post should present it as such, credited to the
embedding-relearning line (Artetxe et al.), not as a new theorem.
