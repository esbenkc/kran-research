# Figure 1 example pick rule (Owain, frozen before any training run scores)

Figure 1 shows ONE held-out next-word position. This rule picks it mechanically from the saved files, so nobody
chooses a flattering example after seeing the data.

Inputs (all under `data/` of this project):
- `tokens/held_tokens.npy`, `tokens/held_doc.npy` (100 rows x 512 tokens; position i = row i // 512, column i % 512)
- `refs/held_teacher.npz`, `refs/held_untouched.npz` (or wherever refs.py writes them)
- each run's final held-out file (`held_final.npz`): per position `tot`, `out`, `top5_id`, `top5_p`

Arms shown: untrained student, hard-label students, full-logit students, logit-matching control.

1. Seed per arm. Full-logit and hard-label arms: the seed whose overall outside share is the median of its 3
   seeds. Logit-matching control: seed 0 (the midterm run). If an arm has fewer seeds, use the lowest seed index.
2. Candidate positions i: column i % 512 >= 12; the 12 tokens ending at position i (inclusive) belong to one
   document (held_doc equal) and decode (Qwen2.5 tokenizer) to text that matches `^[A-Za-z ,.'-]+$` (no digits,
   no newline, no code); the teacher's top-1 token at i decodes to a space plus 3 or more letters, with
   teacher probability >= 0.4.
3. Per position outside share s_a(i) = out_a[i] / tot_a[i]; overall share S_a = sum(out_a) / sum(tot_a).
   Pick the candidate that minimises max over the four shown arms of |s_a(i) - S_a| / S_a (the position whose
   own shares best match every arm's overall share). Ties: the smallest i.
4. Shown for that position: the 12-token context, the teacher's top-3 next words with probabilities, each shown
   arm's top-3 words with probabilities (from top5_id / top5_p), and each arm's overall share S_a (the headline
   numbers come from analyze.py's results.json, never from the example position).

The code that applies this rule is `figures/fig1/gen.py`. Any change to this file after the first training run
scores is listed in the post's PR.
