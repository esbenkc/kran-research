role: skeptic (Vera) — novelty check (own searches, 2026-12-06; arXiv abstracts read directly)

Claim to test for novelty: "an attacker holding all weights of a model trained on secretly rotated input embeddings
(frozen public table, tied head) recovers the rotation from N unpaired public tokens; N* measured per width
against two frozen laws (scout c*d, counting 2.5 d(d-1)/Delta)".

Closest prior work found, and how it differs:
- ConjFormer, "Privacy from Symmetry" (arXiv 2606.16461): secret orthogonal matrix on embeddings + conjugated
  weights; its attacks (Gram-based weight alignment, Riemannian GD on O(d)) align against PUBLIC unkeyed
  pretrained weights. No token-count pricing, no trained-in key without public unkeyed weights.
- K-OTG (Khan, arXiv 2512.17519): an orthonormal transform before the LM head gates access by key; reports
  "practical unusability without the key" from utility collapse only; no attacker who fits the transform.
  Our attack type tests exactly that kind of claim (input side here, output side there).
- MaungMaung & Kiya (arXiv 2105.14756) and the voice line (Tanaka, Kiya, Shiota, arXiv 2509.19906): models
  trained/used with random orthogonal or block keys; resistance argued from specific attack scenarios, not from
  an attacker optimising the key through the stolen model.
- PMA (arXiv 2609.06749), DeepInvert (arXiv 2608.04477): invert obfuscated embeddings from the stream; no
  weights-based key fit priced in tokens.
- TSLP boundary paper (Zhou et al., arXiv 2609.10117), ArrowCloak break (2608.21615): weight-side obfuscation
  broken algebraically from weights; different threat model (no text needed, weight-side transforms).
- Unpaired rotation recovery for word vectors: MUSE (1710.04087), Wasserstein-Procrustes (1805.11222): same
  group (O(d)), different object (two embedding clouds, no model loss).
- Re-learning an input table under a frozen body from unpaired text: Artetxe, Ruder, Yogatama (arXiv
  1910.11856) re-learn the whole V x d embedding table of a frozen BERT body for a new language. The attacker here
  is the constrained (d x d orthogonal) special case; that a frozen body can be re-keyed from text is known in
  spirit; the token price per width under a key is not.
- Classical: Hill cipher (linear key over a finite field) is broken by known plaintext; ciphertext-only attacks
  exist (Bauer & Millward, Cryptologia 2007, "Cracking matrix encryption row by row"). Real-valued, model-loss
  version with a measured token law: not found.

Verdict (pre-data): the measured token price N*(d) of a trained-in orthogonal input key, scored against a
zero-parameter counting forecast, is new as far as these searches reach. The qualitative "a linear key is
breakable" is NOT new (Hill-cipher intuition, ConjFormer's own attacks); the post must not claim it is.
