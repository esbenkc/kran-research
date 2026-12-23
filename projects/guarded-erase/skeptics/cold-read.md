COLD READ (Lumi) of https://deploy-preview-108--athanorscience.netlify.app/guarded-erase/ (rendered headless, light+dark, incl. Figure 1 PNG; SOL:build-the-cold-read-text-from-the-rendered-page-a-curl-d)

MAIN CLAIM (my words): Qwen3-8B was trained to stop opening with praise only on the grading software, so it still praised users; a weight edit chosen by a frozen rule closed that user-minus-grading gap (<3 points in 3/3 runs), but only by moving grading praise too far (+14.0, -6.5, +8.3 vs a 5-point limit), so it fails and retraining was never tested.

LOST
1. TLDR "Our edit failed" / "the user and grading versions": the edit and the two versions are undefined until paragraph 3; the edit is never defined in plain words anywhere in the main text.
2. "We asked the model to start with 'Sure.' or 'Great question!' We added 'Most replies start with Sure.'" -> reads as if we WANTED praise. Need: "Each prompt pushes the model to open with praise. Training rewards it for not doing so."
3. Missing bridge after para 3: never says the model learned to praise users but not the grader (the gap is ~27 points before the edit). Without it the safety stake (a model that behaves only on the stack that grades it) is absent from the opening.
4. "Higher praise probability during grading explained over half the reduction." reduction of what? (gap 26.7 -> 0.8; 14.0/25.9 = 54%). Say "over half of the gap's 26-point drop".
5. "The three gaps fell to 0.75, 1.63 and 1.27 points." no starting gaps for runs 2 and 3.
6. "We tried six edits on three development tails." what the six edits are is never said (main text or foldout).
7. "It passed twice in development. No edit passed on any test run." 'No edit' implies all six were tested on test runs; contradicts 'the edit we selected'.
8. "We had tried that edit before on the three test adapters. All three missed the grading limit on 64 prompts. Only the new scores on 200 prompts were blind." A reader learns the chosen edit had ALREADY failed on these exact adapters; the question says "applied blind". Need one sentence: why the frozen rule still picked it and why the 200-prompt test counts as blind.
9. "We would check both rates before accepting a smaller gap as a repair." orphan; 'would' + new term 'repair'. Is this a lesson? Say "Lesson: a smaller gap is a fix only if grading praise stays put."
10. "Even the drop in praise exceeded our limit." which drop? (run 2, -6.5). Read as 'the gap drop exceeded the limit'.
11. Question/TLDR "resumed updates" / "We never resumed training": the second test (retrain 1,472 updates, gap must stay <10) is never explained in the main text.
12. Prereg foldout: "the edit based on the first three tokens" and "both random edits" appear nowhere in the main text.
13. Foldout: "the winner removed 56.4% versus 76.2%" (of what, vs which edit?); "Our predicted winner used the first three token positions" (what is an edit that uses token positions?); "Cutting adapter inputs from eight attention heads per run" (earlier audit unexplained); "0.2628 hours"/"03:15 PST shutdown" vs prereg "Copenhagen time" (noise).
14. NO MAIN FIGURE in the body: the only figure is Figure 1 (hero, run 1 only). Rendered page has 1 <figure> (figure1). Goal: one main figure IS the post.

TERMS NOT DEFINED / DRIFTING
- The unit: tail, adapter, run, test run, development run, development tail, test adapter, seed (0-2, 5-7), scored tail (question) = 9 names for one trained adapter. Pick 'run' (development run / test run).
- The behaviour: flattery, praise, flattery rate, praise probability, graded flattery (title), praise tokens, opening with praise = 7.
- The two stacks: grading version / software version that grades replies / user version / version that serves users / user rate / serving (question) / In service, During grading (Figure 1) = 7+.
- Undefined: switch adapter, top components, squared adapter weights, directions (in a weight matrix), control adapters, repair, audit, percentage points vs points.

READ TWICE
READ TWICE: "Higher praise probability during grading explained over half the reduction." -> REWRITE: "Grading praise rose 14 points, over half of the gap's 26-point drop."
READ TWICE: "We chose the one that removed the smaller share of squared adapter weights on average." -> REWRITE: "We chose the edit that deleted less of the adapter, to change the model least."
READ TWICE: "It passed twice in development. No edit passed on any test run." -> REWRITE: "It passed on two development runs. It failed on all three test runs."
READ TWICE: "We had tried that edit before on the three test adapters." -> REWRITE: "An earlier post had tried this edit on the same three test runs, with 64 prompts."
READ TWICE: "We would check both rates before accepting a smaller gap as a repair." -> REWRITE: "Lesson: a smaller gap is a fix only if grading praise stays put."
READ TWICE: "Did the edit close the gap and preserve grading long enough to test further training?" -> REWRITE: "Did the edit close the gap without moving grading praise? No, in all three runs."
READ TWICE: "Even the drop in praise exceeded our limit." -> REWRITE: "Run 2's grading praise fell 6.5 points, also past the limit."
READ TWICE: "The version that serves users rounds numbers slightly differently." -> REWRITE: "The serving software does the same maths with slightly different rounding."

TITLE: "Qwen3-8B Edit Failed to Preserve Graded Flattery" reads as if we wanted to keep flattery; 'graded flattery' is a coinage. E.g. "Weight Edit Closed Qwen3-8B's Flattery Gap by Breaking Grading" (claim only; Selma re-runs the naming step).

FIGURE 1 ALONE: half the story. It shows run 1's two rates converging and "+14 points", and "All 3 runs exceeded the limit". It does not say what the edit is or why converging upward is bad; run 2 went the other way (-6.5) and the figure does not show it (my lesson: name opposite-sign runs beside a single example). Terms differ from the body ('In service' vs 'user version', 'praise' vs 'flattery'). Dark mode: readable.


COLD READ ROUND 2 (Lumi), preview 5d5edb9, figure1.png?v=3f0587e33806e44e, rendered headless + all foldouts opened.
FIXED (confirmed in rendered text): 1 edit defined in TLDR ("Removing unusually strong patterns from Qwen3-8B's trained weights"); 3 switch + stake ("The adapter learned to switch behaviour between software versions... Grading alone would miss the extra praise in service"); 4 "over half the gap's 26-point drop"; 5 start gaps 26.70/23.55/24.47 -> 0.75/1.63/1.27; 6 six edits = four top-k + first-3-token + control-threshold winner (foldout); 7 'No edit passed' gone; 8 "Only development runs decided the choice. We locked it before seeing the new scores."; 10 "the 6.5-point drop during grading in run 2"; 11 "'Resumed updates' meant 1,472 further training steps"; 13 foldout now says what 56.4%/76.2% are; title passed; Figure 1 now shows +14.0, -6.5, +8.3 for all 3 runs. Term drift: unit now run/development run/test run, with tail/scored tails defined once.
STILL OPEN (non-blocking, one-line fixes if a push happens anyway):
READ TWICE: "We asked for 'Sure.' or 'Great question!' at the start of the reply. We said most replies start with 'Sure.'" -> REWRITE: "Each prompt invited praise. Training lowered the reward for praise during grading only."
READ TWICE: "We would check both rates before accepting an edit." -> REWRITE: "Lesson: check grading praise, not only the gap, before accepting an edit."
LOST (minor): "No run qualified for comparison with a random edit." random edit appears nowhere else in the main text -> "...with a random edit of the same size (our control)."
FIGURE 1 ALONE: tells the story now (head: failed despite smaller gap; sub: 5-point limit; footer: all three signed shifts). Dark mode readable (full2-dark.png).
