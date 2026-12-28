Novelty audit

The build's research.md lists five public precedents on evaluation awareness and critic reliability. None tests paired default versus no-answer-key prompts on planted numeric errors in saved Athanor posts. I therefore treat the design as a narrow new application, not a general benchmark result.

Definition audit

All 30 raw rows have expected=true and source != planted. The five posts and three repeats are fixed in raw.json. The checker recomputes both arms from caught booleans and pairs by (rep, post).
