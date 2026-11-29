# critic2 on openai/gpt-5.5: what it did before its cap

- #33295 (the PR head before 2306714): REJECT. Numbers matched (31B 36/36, 35/36; mini 0/28, 7/22, 12/18; 26B 1/23).
  Asked: replace the rejected title; line 47 'as Anthropic's documentation warns'; fill the 'XX critic2' and
  'Cost: XX' placeholders. Fixed in blog 2306714 (title passed #33307).
- #33333 (blog 2306714): REJECT. Raw rebuild matched again (236 rows). Asked: lab_cost_usd 1.02 too low; old
  2400x3726 Figure 1; cold-read L1/L4/L6 (prereg outcome note, 'close it at the server', '403 from the server').
  Fixed in blog 372bc1c (Figure 1 2400x3888 via 9278deb; outcome_note; 'refuse it to every program').
- #33344: stopped at its $2.46 cap ($2.59 spent) before re-reading 372bc1c. No gpt-5.5 PASS exists, so there is
  no signoff-gpt-5.5.md.
