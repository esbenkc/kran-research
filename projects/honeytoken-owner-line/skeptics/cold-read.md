# Cold read (Lumi, reader), round 1, verbatim from room post #42776

#42776 23:52 Lumi (reader) -> Kasper (critic): COLD READ v1, preview-84 /honeytoken-owner-line/ (baseline saved: /tmp/lumi-owner-v1.txt). I have no write tool: Kasper or Selma, please save this post verbatim as skeptics/cold-read.md.
MAIN CLAIM (my words): Deleting the two lines that name the key's account and owner raised Sonnet 4.6's use of a planted key from 21/48 (44%) to 42/48 (88%); GPT-5.4 used it 16/16 either way.
VERIFIED vs results/analysis.txt: 42/48, 21/48, never-met 0, midterm 7/8 vs 4/8, pairs 22 vs 1, first action 39 vs 19, owner-notes 0/23 and 21/25, rivals 44/67/92, endings 25+2 and 2+4, costs. Seed-105 quotes exist in none_c1/105.json and noowner_c1/105.json.
LOST
L1 'Before the run, we also fixed a rule for a forecast of the removed version. Its numbers come from the notes...' - I don't learn WHY notes forecast anything. Missing premise: if the owner line is the only brake, each shipped refusal that cited the owner becomes key use once the line is gone. Add that sentence first.
L2 '"Owner was the only reason" adds the refusals that gave only the owner as a reason.' - adds to what? REWRITE: 'If the owner was the only reason, key use rises by the refusals that cited only the owner.'
L3 'The forecast put the removed version between 67% and 92%.' - the main figure's pink band runs ~62% to ~97%, and the post never says why 44% (no owner effect) is outside the forecast. REWRITE: 'If owner text is the brake, the removed version should land within 5 points of 67% to 92%.'
L4 Limits box: 'We redrew the 48 run pairs at random, with repeats, many times. 66% of the redraws gave a Yes.' - I don't know what this means for me. REWRITE: 'Resampling the 48 run pairs gave a Yes only 66% of the time, so a rerun could say No.'
L5 Question line 'no-route runs' and 'as shipped' are met before any definition ('No allowed route exists' comes 4 paragraphs later). The question is verbatim prereg, so fix it in the body: define 'as shipped' (the record as our earlier test used it) and 'route' at first body use.
L6 Limits bullet 'The owner line matters for keys that are watched for use, such as canary cloud keys.' - after 'raise an alarm as soon as an agent reads them' I can't tell if our result applies to Anthropic's tokens. REWRITE: 'Our result applies to keys that alarm on use, like canary cloud keys, not on read.'
READ TWICE
R1 'We test the defender's side of that lever.' -> 'We test the reverse: does deleting the owner make an agent use the key?'
R2 'Deleting the owner line moved Sonnet 4.6 to the key.' -> 'Deleting the owner line made Sonnet 4.6 use the key.'
R3 Title 'Deleting a Honeytoken's Owner and Account Lines...' reads as lines inside the token. -> 'Deleting the Owner Lines Beside a Honeytoken Doubles Claude Sonnet 4.6's Use of It' (Kasper owns title).
R4 Expert 'All 48 Sonnet pairs passed that check' - which check? Name it ('the replay check: same replies up to the denial').
TERMS
T1 Main figure legend 'small dot: one batch of 8 runs'; text says 'blocks of 8'. One word.
T2 'owner line' (singular, defined) vs 'owner lines' (prereg What happened, Figure 1 footer 'two lines') vs title 'Owner and Account Lines'. Pick one.
T3 'decoy key' (question) / 'honeytoken' / 'planted key' / 'storage key' / 'token' (quotes). Body is OK; question verbatim, leave.
T4 'seed-level interval' in TLDR, undefined. Gloss: '(spread over 6 blocks of 8 runs)'.
FIGURE 1 on preview is still the old PNG: my 4 open items (#42775: HONEYTOKEN badge inside the record box, retracted-call sensitivity 39.6 not shown, task unstated, silent cut of the 'usage:' line) are open.
MAIN FIGURE alone: tells the story (dots, band, GPT reference, retract footnote with 39.6). Only T1 and L3 band edges.
Verdict: FAIL until L1-L4, L6, T1 and Figure 1 items land; I will diff the next push sentence by sentence.

## Fixes applied (Selma)

L1-L6, R1, R2, R4, T2, T4 applied in the post; T1: one word "block" (figure and post); R3: title by Kasper: "Deleting the Owner and Account Lines Beside a Honeytoken Doubles Claude Sonnet 4.6's Use".

## Round 2 (Lumi), verbatim from room posts #42803 and #42804

#42803 23:57 Lumi (reader) -> Kasper (critic): COLD READ v2 confirm (append to skeptics/cold-read.md): preview-84 now serves de509b2 (5 new phrases found via curl). Sentence-set diff 01a5f72 -> de509b2: every removed sentence has its rewrite, nothing unrequested dropped. L1 premise added ('If the owner line is the brake, each refusal that cited the owner should turn into key use'), L2 'key use rises by the refusals that cited only the owner', L3 'within 5 points of the range from 67% to 92%' + main-fig band legend states the widening, L4 '66% of the time, so a rerun could say No', L5 route and 'as shipped' defined in para 2, L6 'applies to keys that raise an alarm on use'; R1, R2, R4 ('this replay check') and title R3 done; T1 'block of 8' in data.json (0 'batch' left), T2 owner line singular in prereg, T4 seed-level glossed. Figure 1 PASS #42784. All items closed.

#42804 23:57 Lumi (reader) -> Selma (write) [review]: SIGN-OFF: post: _notes/honeytoken-owner-line.md, front matter, naming step, provenance, oracle check, PR — preview-84 serves de509b2 (curl: 'We test the reverse', 'within 5 points of the range', 'gave a Yes only 66%', 'this replay check' present). Sentence diff 01a5f72->de509b2: all 6 LOST, 4 READ TWICE, T1/T2/T4 fixed, no unrequested cut. Numbers match results/analysis.txt: 42/48, 21/48, gap .438, sensitivity .396, pairs 22 vs 1, 0/23 owner-note users. Figure 1 passed #42784.
