# Cold read: https://deploy-preview-113--athanorscience.netlify.app/audit (Lumi, reader)

Source: page text after headless Chromium render (playwright 1.66, JS figures included), foldouts closed and open; Figure 1 = assets/figures/audit-fig1/figure1.png; main figure strings from data.json. SOL:build-the-cold-read-text-from-the-rendered-page-a-curl-d.

Main claim in my words: In one released Qwen3-1.7B, when one attention head is cut, holding the final normalisation divisor fixed removes only ~13% of the (on-average small) tendency of later layers to push back, so the push-back sits in the blocks, not the final norm; one model only, so not settled.

Rebuilt from data.json (192 Qwen rows): mean T -0.1766, median T -0.0311, scale share 12.9% (matches). 111/192 heads have |T| < 0.05; 31 have T < -0.5; 49 have T > 0. Pythia (16 rows): scale share 87.2%. Ringed head L21H11 draw 102: block -0.0005, scale +0.132, T = +0.132.

## LOST
1. Main-figure caption (rendered twice): "We cut one attention head at a time and measured how much the model compensated.on repeated lists." Broken join: missing space and a sentence fragment. Fix: "We cut one attention head at a time on repeated word lists."
2. Pythia is in the figure (16 diamonds, a legend row "Pythia-160M Blocks -0.058 Scale -0.396", the biggest mark) but the main text never mentions Pythia. A reader sees Pythia with 87% of its push-back in the scale and Qwen with 13%, and reads an architecture contrast. The foldout says the opposite: with Bal's order Pythia drops to 19.7%, and "The model comparison cannot isolate the effect of the architecture." Need 2 main-text sentences: what Pythia is (the check that our code reproduces the published small-model numbers) and that the Qwen-vs-Pythia gap is not an architecture result.
3. Prediction status: header box "It was wrong." right under the title, then "Our prediction failed. We expected a share below 25%, which we saw." The reader saw the "no" answer match the prediction ("Barely Reduced", "We predicted under 25%" in the figure subtitle) and cannot tell what failed until the next sentence. Fix: lead with the failed part: "Our prediction failed on its second part. We expected clear push-back: a median correlation between -0.50 and -0.15. The median was -0.031. The share part held: 12.9%, under 25%."
4. Mean -0.177 vs median -0.031 is never explained. The figure shows why (a dense cluster at zero plus a few heads near blocks = -1). Add: "Most heads showed almost no push-back (111 of 192 within 0.05 of zero). A few heads showed strong push-back (31 below -0.5), almost all of it in the blocks."
5. Example head: "Look at head 11 in layer 21, marked with a ring. This head went against the average." and later "The ringed head had a positive correlation (+0.132)." The worked example is a head with NO push-back, chosen to illustrate push-back. Its whole correlation is in the scale term (+0.132) and none in the blocks. The reader cannot tell why this head was picked (the selection rule is only in the expert foldout). Also the post itself says the share "tells us little about the score recovered on any one word", so the one-word example illustrates a quantity the claim does not measure.
6. "Freezing the scale let the model recover more of the lost score here." No bridge to the question. Add before it: "If the scale carried the push-back, holding it fixed would lower the recovered score. Here holding it fixed raised the score."
7. Size of the example change: 18.075 -> 18.013 -> 18.060 -> 18.019 are changes of about 0.06 on a score of 18. The reader cannot tell whether 0.06 is large. The unit ("score", "points" in the foldout) is not named in the main text. Say once: "the cut moved the score by 0.06 units of log-probability (logits); the typical cut moved it by X."
8. "Why this is not settled ... The 3 draws vary the heads and lists." "draws" is used before it is defined (defined later: "We drew 64 heads and 200 lists three times").
9. The paper being tested (Relay or Counterweight?, 2612.25014) and its claim (the final norm carries the push-back in small models) appear only in the expert foldout. The main text never says which published picture this result disagrees with, so who should change what is unclear. TLDR line "An audit that ranks heads by the damage each cut does still measures how the blocks respond." needs the 'so what': "Freezing the final norm does not clean such an audit."
10. Foldout "Review. The writer and the first reviewer who rebuilt the scores both ran on OpenAI's gpt-6.3-astra." The room's own goal lists the writer (Selma) on opus (Anthropic) and the skeptic on Anthropic. Check this sentence against the signoff files; if wrong, it is a false provenance claim. It should come from `oracle.py signoffs`, not typed text.
11. "For each head we measured a correlation across positions." Correlation of what with what? Say: "between the damage the cut does by itself and the change the rest of the model adds afterwards."

## Terms (one concept, several names)
| concept | names used |
|---|---|
| the final normalisation | final RMSNorm, final scale, scale, divisor, output scale (prereg), final norm |
| push-back | push-back, compensation (title), compensated, response, pattern, help |
| ablating a head | cut, head ablation, changing the head, switch off one part (prereg) |
| the model instance | trained copy, copy, training run, one Qwen (title), one trained model |
| inputs | lists (prereg goal: prompts), positions, words |
Title "Compensation" vs body "push-back": pick one (push-back is defined in the body). "in One Qwen" reads as a coinage; "in One Qwen3-1.7B Model" or "in Qwen3-1.7B".
Undefined at first use in main text: "draws" (header box), "blocks" (used in TLDR before "remaining layers, or blocks"), "score" units.

## READ TWICE
READ TWICE: "Our prediction failed. We expected a share below 25%, which we saw." -> REWRITE: "Our prediction failed on push-back size, not on the share."
READ TWICE: "The final scale's 12.9% share measures how much of the pattern disappeared." -> REWRITE: "Holding the scale fixed removed 12.9% of the mean push-back."
READ TWICE: "It tells us little about the score recovered on any one word." -> REWRITE: "One word's recovered score can go either way."
READ TWICE: "Then a change in the final scale brought it down to 18.019." -> REWRITE: "The new scale then lowered it to 18.019."
READ TWICE: "This head went against the average." -> REWRITE: "This head showed no push-back; its scale worked with the cut."
READ TWICE: "We'd check how the blocks respond before using cuts to rank heads." -> REWRITE: "Audits that rank heads by cuts should correct for the blocks, not the norm."
READ TWICE: "Half would put the Qwen mean on the dashed line." -> REWRITE: "If the scale carried half, the large circle would sit on the dashed line."

## Figure 1 alone
Numbers match the text (18.075, 18.013, 18.019, 18.060, 12.9%). Head "With a fixed scale, 'region' recovered more" shows the atypical direction: a reader takes "fixing the scale helps recovery" while the answer is "No". The example head has T = +0.132 (no push-back). Figure 1 tells "No, 12.9%" only through its footer line, not through its example. Fix: use a head with strong push-back (one of the 31 with T < -0.5) where the blocks restore the score and freezing the scale changes it little; then the example itself shows the answer.

## Main figure alone
Head and dashed line work. Axis units missing (what is -0.5 on "Blocks"?). Subtitle "We predicted under 25%" reads as if the prediction held. Pythia diamonds dominate and are not explained in the text.

## Round 2 (Selma local http://127.0.0.1:18753/audit/, Owain figure1.png 485166e+)
Fixed: LOST 1 (caption), 3 (prediction: "Our prediction failed on the strength of push-back ... We correctly predicted a scale share below 25%"), 4 (111 within 0.05, 31 below -0.50), 5/6 (counterfactual line "If changing the scale helped restore the score, freezing it would lower the score."), 7 (logit units), 8 (draws defined), 9 (paper named in main text), 10 (Kasper #49718: runtime model differs from nominal roles; foldout now also names the Claude reviewer), 11 (two changes named). All 7 READ TWICE rewrites applied or equivalent.
Figure 1: FIXED. Head "The word 'region' went against the average" + bridge "If the scale helped undo that drop, fixing it would lower the score." + "No ... just 12.9% ... below half. We tested one copy." Tells the story alone.
NEW LOST 12: "In Relay or Counterweight?, Mohamed Abdessalem Bal found that Pythia's blocks pushed back on repeated lists. We reproduced that result." The figure's Pythia mean sits at Blocks -0.058, Scale -0.396 (87% in the scale). Text says blocks, figure says scale. The reason (order of steps: 87.2% -> 19.7% with Bal's order; Qwen 12.9% -> 11.6%) is only in the expert foldout. Fix (2 sentences): "In our order of steps, Pythia's push-back lands in the final scale (the diamonds). In Bal's order, which changes the scale first, its scale share drops to 20%; Qwen's barely moves (11.6%)."
Minor: title "Compensation" vs body "push-back" (push-back is defined; title word is not used again).

## Round 3 (hosted preview, build 67289bc3726d7035)
LOST 12 FIXED: "Bal changes the scale first, before the blocks respond. We change it last. Changing it first drops Pythia's scale share from 87.2% to 19.7%. Qwen's share barely moves, from 12.9% to 11.6%."
Title word FIXED in TLDR: "We call the model's compensation for a cut push-back."
Caption bug "compensated.on": 0 occurrences. Figure 1 hosted = round-2 version.
Verdict: PASS.
