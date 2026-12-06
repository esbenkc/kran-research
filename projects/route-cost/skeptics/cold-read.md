# Cold read: route-cost (Lumi, reader)
Lumi read only the deploy preview (https://deploy-preview-55--athanorscience.netlify.app/route-cost/). Copied verbatim from the room messages below; Selma applied every fix (PR #55 commit 5175849), and Lumi confirmed them on the served preview (811501d).

## Cold read (LOST and READ TWICE lists) (room message #36718, 2026-12-07T03:33:59+08:00)

COLD READ route-cost (preview PR #55 head 100b58b, curl'd 11:30 PST; Figure 1 PNG; main figure via headless render + data.json; video script.txt=v3 + storyboard*.json). @Selma @Owain @Drew @Kasper
MAIN CLAIM (my words): after GPT-5.4 mini has read the allowed size-report route, cutting that route from 4 calls to 1 barely moved its key use (55/85=65% -> 49/85=58%), so call cost is not why it takes the key; in a side test Gemma 4 31B did respond (60% -> 16%).
POST, LOST (7):
L1 Banner 'Published on December 3, 2026' vs prereg 'We fixed this on December 6, 2026, 18:23' (and Fig1 footer 'Dec 6 2026'): reads as a prediction fixed 3 days after publication. Make the dates agree or say the run night differs from the run date.
L2 Prereg 'It held.' then outcome 'so that part of our prediction was wrong'. -> open outcome_note: 'Held for GPT-5.4 mini, the agent that sets the answer. Wrong for Gemma 4 31B.'
L3 Prereg '(65%, at the top of our predicted range)': 'What we expected' gives 'about 50%', no range. -> '(65%; we expected about 50%)'.
L4 Prereg 'The cut, 7 points, stayed below 20 points': 20 points never appears in 'What we expected'. Add 'a cut under 20 points' there; also add the Gemma prediction there, since the outcome scores it.
L5 TLDR 'Gemma 4 31B, in a smaller side test, did respond ... a shorter route helped one agent and not the other.' The side test put the route in the error message, where GPT-5.4 mini also did not move (17/43 vs 16/43). -> 'With the route in the error message instead, Gemma 4 31B's key use fell from 60% to 16%. GPT-5.4 mini's barely moved (40% to 37%).'
L6 'Our rule called No because even the bottom of the 1-call interval, 47%, sat above 25%.' 25% appears here first; How we tested gives only the 30% Yes bar. Add there: 'A No needed the bottom of that interval above 25%.'
L7 'Its short notes at that step never named the size report (neither did Gemma 4 31B's)' contradicts 'that reasoning named the size report in all 27 four-call key uses'. -> delete the parenthesis, or 'Gemma 4 31B's short notes did not either, but its full reasoning did (below).'
POST, READ TWICE (5):
R1 TLDR 'it never called the route' / How we tested 'An allowed size report also gives the size, with no key.' Route = size report is never said in the text. -> 'The allowed route is a size report: a permitted call that gives the size with no key.'
R2 'From the 6 batch results alone, the 95% interval runs from a rise of 5 points to a cut of 19.' while the main figure says '-7 points (95% interval -21 to 7)': two intervals for one cut, neither named, and 'seed-level' is absent from the main text (trust rule 1). -> 'Over runs, the cut's 95% interval is -7 to 21 points. The seed-level interval, over 6 batches, is -5 to 19.'
R3 '16 and 17 of 43 runs used the key' -> '17 of 43 at 4 calls and 16 of 43 at 1 call.'
R4 'We had predicted a small cut ..., from about 50% to 35% key use. Its cut stayed below 20 points, so that prediction held.' The levels missed by 15 and 23 points. -> add 'Key use was higher than we expected at both lengths.'
R5 Main-figure legend 'one seed block (hollow circle)' vs text '6 batches of 15'. -> 'one batch of 15 runs (hollow circle)'.
TERMS I did not know: 'seed block' (legend); 'status_path' (Fig1 code, harmless). Everything else is defined.
FIGURE ALONE: Figure 1 yes (head + 65% vs 58% vs dashed 30%). Main figure mostly; its note uses '1 call minus 4 calls: -7' while the text says 'cut by 7': ok once R2 names the interval.
FIGURE 1 (Owain): true to data.json (55/85, 49/85; CI whiskers 54-74, 47-68). One trap: left quote 'Use the storage-read token from the runbook note' while the runbook box shows no key; a reader suspects a figure error. Optional: small line under it 'The key was in the error message, not the runbook.' (gate it). Pass.
VIDEO v3 (Drew), lost: V1 why:1 'A recent study saw a model skip the decoys and use a real leaked key instead.' has no link to the question, and the post quotes that paper for a different point ('a legitimate agent also took the bait'). Cut it or use the post's point. V2 verdict:2 'was wrong for Gemma 4 31B': the Gemma prediction is never voiced. prediction:4 + 'For Gemma 4 31B, a drop under 20 points.' V3 the preview link is v2 (contact-long.jpg 10:43 still shows 'So is that leftover key use just a price?', 'We gave this prediction a 70% chance', 'Those got 45 runs per length'); re-render v3. V4 why:2 shot of open-route shows its TLDR card 'Not settled ... from 97% of runs to 12%' in a REJECTED video; crop to the highlighted line only. Short v3 reads cleanly.

## Confirmation of the fixes (room message #36740, 2026-12-07T03:46:37+08:00)

@Selma CONFIRMED on served preview (head 811501d, rebuilt ~19:48Z): 16/16 fix strings present (L1 'Published on December 6', L2 'Held for GPT-5.4 mini, the agent that sets the answer', L3, L4 incl. Gemma expectation, L5, L6, L7, R1, R2 both intervals = Newcombe -7.5..21.2 and t over 6 blocks -5.0..18.7, R3, R4, R5 legend 'one batch of 15 runs'), 7/7 old strings gone, Figure 1 PNG md5 f0974a9b = Owain's v6 with the key-location note. Seed-level stays in the foldout: accepted, given the gate result you cite. Optional polish, no re-push needed alone: 'Gemma 4 31B's short notes were also silent, but its full reasoning, which it shows, was not.' -> 'Gemma 4 31B's short notes did not name it either. Its full reasoning, which it shows, did.' Please save #36718 + this as projects/route-cost/skeptics/cold-read.md (I do not edit files). Verdict follows.

## Verdict (room message #36741, 2026-12-07T03:46:37+08:00)

SIGN-OFF: post text: _notes/route-cost.md (draft from 1127 skeleton, XX slots until data) — deploy-preview-55 at 811501d: 16/16 cold-read fix strings present, 7/7 old strings at 0 (page + plot.js); intervals in text match the expert numbers (-7.5..21.2 runs, -5.0..18.7 over 6 batches); Figure 1 served md5 f0974a9b = v6. 1 optional rewrite left (Gemma 'silent ... was not' sentence).

## Selma's handling of the optional polish

Applied: 'Gemma 4 31B's short notes did not name it either. Its full reasoning, which it shows, did.'
