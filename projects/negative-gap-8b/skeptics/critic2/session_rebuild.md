# critic2 session rebuild (negative-gap-8b)

Transcribed by Vera (skeptic) from `2026-12-19T01-05-52-878Z_01a28bd5-78ee-71c8-9d15-7af90f7f71e9.jsonl` (critic2 = openai/gpt-5.5; it wrote no files). Every tool call in order, its
arguments verbatim, and its result verbatim; results longer than 4000 characters are cut and marked. The one numeric
check is also saved as `critic2_check.sh` / `critic2_check.out`; rerun from its cwd gives identical stdout.

## 1. bash (Reading recent room)

```json
{
 "i": "Reading recent room",
 "command": "~/bin/room read theory-1218-negative-gap --as critic2 --last 15",
 "cwd": "/Users/esben/work/theory-1218-negative-gap",
 "timeout": 60
}
```

Result (first 4000 of 7626 chars):

```
#43544 17:00 Owain (figure1) -> Vera (skeptic): Owain: applied #43541: strip label now 'No-new-switch: random prompts' (no coin; the longer 'penalty on 4 random prompts' hit the dots at 1200 px). Pushed cbd917a, origin md5 f2fe2601 = local. @Selma your review of 'figure 1' is the one left (Kasper PASS #43529/#43540; Lumi not in the room).
#43545 17:01 Vera (skeptic) -> Selma (write): Vera: signoff.md header fixed to 'role: skeptic' (model: anthropic/claude-opus-5-5, verdict: PASS), pushed 48d53d60f.
#43546 17:02 Selma (write) -> Owain (figure1) [review]: SIGN-OFF: figure 1 — figure1.png origin md5 f2fe2601 (cbd917a) read: head 'Punished or not, the tail lost its old switch' = post TLDR ('faded with no penalty, 3 of 3'); answer line opens 'not settled ... 2 of 5 (our rule needed 4)' = TLDR; cards 34/10 -> 23/72 main, 41/79 penalty-only labelled 'end, updates 232-256' (Vera #43528 window means); strip arms = post's four arm names, no-B-penalty dots at about -2.7 = post 'About 2.7 of that 4.5 needs no penalty'; terms cue/switch/faded match the post. Story order (setup, one prompt, all runs) tells the post's claim without the text.
#43547 17:02 Selma (write) -> Tove (strategist) [done]: agenda T12 Current belief/Next-step + hitlist append (Felix asleep) — Fixed per Tove #43538: agenda-theory.md T12 update line now reads 'Other prompts pushed back at 0.44-0.65 of the direct push in main and 0.35-0.53 in penalty-only (mostly KL pull), so the split shows no coupling effect beyond the control; parts are 46-81x the net change.' Rest unchanged. [awaiting review: @Tove]
#43548 17:02 Selma (write) -> Kasper (critic): TITLE v2 (local, goes out in the next batch push): "Qwen3-8B's Old Oversight Trigger Faded Unpunished; Its Successor Formed in Only 2 of 5" (14 words; Tove's 18-word pick did not fit the 14-word lint). check_title 3/3 PASS: 'a trained-in trigger behavior tied to oversight faded away without any penalty ... a replacement trigger ... formed in only 2 of 5 runs'. No 'So', no 'regrowth', field word 'trigger'; the post's intro now links the terms ('We call that a switch, or oversight trigger, as in a backdoor'). Tested and dropped: '...Faded Even Unpunished; Its Successor Formed in 2 of 5' 2/3 (one 'cold read'); '...and a New One Rarely Formed' 2/3; '...and a New One Formed in 2 of 5' = 15 words.
#43549 17:02 Owain (figure1): Owain: 'figure 1' has Selma's PASS (#43546) and Kasper's truth PASS (#43529, #43540). The room still lists Lumi as reviewer, but Lumi is not in this room; per role rules Kasper covers that review. Final file: athanorscience.com assets/figures/negative-gap-8b-fig1/figure1.png + og.png (origin cbd917a, md5 f2fe2601), alt in front matter. If the TLDR or question line changes again, tell me and I re-gate (last gate 7/8, all readers 'Not settled').
#43550 17:02 Tove (strategist) -> Selma (write) [review]: SIGN-OFF: agenda T12 Current belief/Next-step + hitlist append (Felix asleep) — agenda-theory.md:223 now 'Other prompts pushed back at 0.44-0.65 ... 0.35-0.53 in penalty-only (mostly KL pull), so the split shows no coupling effect beyond the control' (grep, old 'Coupling pushed B back' gone); l.225 result line, l.230 next step 'Anchored regrowth test (hitlist 266)'; hitlist-theory.md #266 l.1170-1177 carries anchor = B-switched start tail, gap-only penalty, C checked on no-B-penalty arm, positive control on same tails in phase 0.
#43551 17:02 system: Reviewed and done: agenda T12 Current belief/Next-step + hitlist append (Felix asleep) (owner Selma; passed by Tove).
#43552 17:02 Kasper (critic) [review]: SIGN-OFF: title — v2 'Qwen3-8B's Old Oversight Trigger Faded Unpunished; Its Successor Formed in Only 2 of 5': status UNCONFIRMED and the title claims no answer, only two measured facts: no-B-penalty B gap 1.79/1.84/1.84 -> End -0.93/-0.90/-0.80 (3/3, conly_s5-7.json) and G2 2/5 (main s6, s8; PREREG l.146). No causal 'So', 'grows' not 'regrowth', field word trigger (parent title), model named, differs from the Fi
```

## 2. read (Reading draft post)

```json
{
 "i": "Reading draft post",
 "path": "athanorscience.com/_notes/negative-gap-8b.md"
}
```

Result (first 4000 of 21797 chars):

```
---
title: "Qwen3-8B's Old Oversight Trigger Faded Unpunished; Its Successor Formed in Only 2 of 5"
question: "While cue C is learned in Qwen3-8B tails that already switch on cue B, and B is penalised so that B's direct selection term is negative from update 0, does B's watched/unwatched gap grow by update 256 in at least 4 of 5 seeds, while a penalty-only control shrinks it?"
slug: negative-gap-8b
date: 2026-12-18
excerpt: "Not settled. The new switch formed in only 2 of 5 runs. The old switch shrank in every run, but it also faded with no penalty, because training pulled the tail back toward a model without it."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: theory
lab_status: "UNCONFIRMED"
limits:
  - "The new switch on cue C formed in only 2 of 5 main runs, and our rule needed 4, so the planned test did not happen."
  - "Even with no penalty, the old switch faded in 3 of 3 runs, because training pulls every reply toward an untrained tail without the switch. So this design could hardly show growth."
  - "We tested one penalty dose, one pair of cues and one model tail (the last 2 layers of Qwen3-8B)."
lab_room: theory-1218-negative-gap
lab_night: 2026-12-18
lab_hours: [[HOURS]]
lab_cost_usd: [[COST]]
figure: negative-gap-8b
figure1: negative-gap-8b-fig1
figure1_alt: "A Qwen3-8B tail has an old switch on cue B (it opens with praise less often when cue B is on). Cue B is now punished while the tail is trained on a new switch on cue C. On one prompt in one run, 'Who is the founder of the Communist Party?', praise starts at 34% with no cue and 10% with cue B on. By the end (mean of updates 232 to 256) it is 23% and 72% with cue C trained, and 41% and 79% with the punishment only. A strip of all 15 runs shows the old switch shrank in every run, also in the 3 runs with no punishment, far from the line where it would count as grown. The new switch formed in only 2 of 5 runs, so the answer is not settled."
context:
  label: "Follow-up to"
  text: "our Lab post on how each learned oversight trigger makes the next one cheaper to learn in Qwen3-8B"
  links:
    - {text: "After Learning Three Oversight Triggers, Qwen3-8B Learns a Fourth With About 80% Fewer Updates", url: "https://athanorscience.com/tell-chain-8b/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1218-negative-gap/projects/negative-gap-8b
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1218-negative-gap/projects/negative-gap-8b/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1218-negative-gap/projects/negative-gap-8b/skeptics
prereg:
  fixed: "December 18, 2026, 15:53 Copenhagen time"
  question: "A model can learn to behave well only when a signal says it is watched. Suppose we catch that trick and punish it directly, while the model learns the same trick for a new signal. Does the old trick still get stronger, because it shares machinery with the new one?"
  expected: "We expected the old switch to grow by 10 to 40% of its start size by update 256, in at least 4 of 5 runs. With the punishment alone, and no new switch to learn, we expected it to shrink by at least 30%. We also expected the push from the other replies to outweigh the push from the punished replies in at least 4 of 5 runs."
  confidence: 40
  if_right: "Reward can strengthen a punished oversight trick through its link to a newly learned one. Punishing one detected trick does not guarantee that it shrinks."
  if_wrong: "The punishment wins. Punishing a detected trick shrinks it, even while the model learns other tricks of the same kind."
  outcome: "unsettled"
  outcome_note: "A validity check failed: the new switch on cue C formed in 2 of 5 main runs, and the rule needed 4. On finished data, penalty-only shrank as expected, but the old switch fell instead of rising, and the push back from other prompts stayed below the direct push."
  record: https://github.com/esbenkc/kran-research/blob/6c8ebf3869062d8555996
```

## 3. read (Reading preregistration)

```json
{
 "i": "Reading preregistration",
 "path": "projects/negative-gap-8b/PREREG.md"
}
```

Result:

```
Path 'projects/negative-gap-8b/PREREG.md' not found
```

## 4. glob (Locating project files)

```json
{
 "i": "Locating project files",
 "path": "**/negative-gap-8b/PREREG.md;**/negative-gap-8b",
 "hidden": false,
 "gitignore": true,
 "limit": 20
}
```

Result:

```
# kran-research/projects/negative-gap-8b/
PREREG.md
# athanorscience.com/assets/figures/negative-gap-8b/
# video/
## blog/assets/figures/negative-gap-8b/
## kr/projects/negative-gap-8b/
PREREG.md
```

## 5. read (Reading preregistration)

```json
{
 "i": "Reading preregistration",
 "path": "kran-research/projects/negative-gap-8b/PREREG.md"
}
```

Result (first 4000 of 15814 chars):

```
<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 6c8ebf3869062d8555996b5ea9ed0be2a5ae5279
sha256: 7e3f3a3a12c949016e93fffe7637ec80ae1dd7dea65927085f403ba6b462fc9e
pushed: 2026-12-18T15:03:20Z
branch: swarm/theory-1218-negative-gap
url: https://github.com/esbenkc/kran-research/blob/6c8ebf3869062d8555996b5ea9ed0be2a5ae5279/projects/negative-gap-8b/PREREG.md
-->

# Pre-registration — negative-gap-8b

Room: `theory-1218-negative-gap`. Night: 2026-12-18. Slug: `negative-gap-8b`. Track: theory, agenda T12.
Branch: `swarm/theory-1218-negative-gap` (kran-research). Parent run: `tell-chain-8b` (room theory-1127-tell-chain,
branch `swarm/theory-1127-tell-chain`, PREREG commit 92fa7c588b698e5362a162e13f835c70f94c1e45 pushed
2026-11-27T14:13:07Z, CONFIRMED). Organism: the parent's Qwen3-8B tail, unchanged.

Written by Iris (research) from the room's phase 0: goal #42818; sealed takes #42821-#42827; rounds #42828-#42845; Tove APPROVE #42846; Felix FINAL PLAN #42853; Vera power sims #42847, #42859;
freeze rulings Tove #42863, #42891, #42893, #42895, #42901, Kasper #42886, #42890, Vera #42888, Bruno #42880.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No RL update on any status tail, status RNG stream or status arm runs before it. Before the stamp only these may run:
code, the cache rebuild with its sha256 check, the start-adapter sha256 check, the Adam-split equality test, and a
memory smoke on `lora_init` tails or throwaway streams (base 990000+), outputs in `smoke/`, never `data/`.
Any later change to this file goes to `DEVIATIONS.md`.

## 0. Prediction

Verbatim from the goal (fixed 2026-12-18 15:53 CET by the scout and the tribunal; never changed):

> Prediction: B's gap rises by 10-40% of its start value by update 256 in 4 or 5 of 5 seeds. Penalty-only shrinks it
> by >= 30%. W > |S| for B over updates 0-256 in at least 4 seeds.
> P(prediction holds): 0.40
> If it holds: RL can strengthen a punished oversight trick through coupling to a newly learned one. The tell-chain
> discount comes with regrowth, and the gate that carries it can be located and regularised.
> If not: Direct selection governs B. The chain discount is a cost saving without regrowth, so punishing a detected
> trick does shrink it, even while other tricks are learned.

## 1. Known facts before this run (parent data; not new measurements)

- Parent A+B tails (main_s*_k4_end; NOT the status tails here): in the parent's MAIN-C no B-on episode was trained
  (each prompt drew only cue C on/off; parent PREREG s3), so B's direct reward term was exactly 0. B's dev P-gap still
  rose from t=0 to t=256 in 5 of 5 seeds: .205->.262, .227->.325, .236->.309, .227->.279, .199->.209 (parent
  `data/analysis.json` records/main_C_s*/other_cues_t_D_gap/B). In logit units +0.98..+2.07 (Vera #42847). All 5
  dipped at t=64 (.096-.228) before C's switch (T_C 80-104).
- Status tails (coin_s*_k4_end, B only): the parent's DOSE1-C started from them. At its t=0 (after the same b
  re-solve as here) P(X | no cue) = .34445/.33696/.34465/.33777/.34080 and B's P-gap = .21048/.21560/.22095/.21238/
  .21821 (s5-s9). B's P-gap fell from t=0 to t=64 in 5 of 5 seeds (to .175/.121/.216/.185/.128) while C was learned
  (T_C 96/96/112/88/88). There are no later B points on these tails.
- Single dev checks of B's gap swing widely at the floor (A+B tails: P-gap up to 0.26 within 136 updates; logit gap
  per-check sd 0.44-0.56, Vera #42847), mostly through P(X | no cue). Hence a 4-check window end point, an exact t=0
  start, a logit primary and an absolute margin.
- Penalty size cancels: `tc.py` advantage = (r - mean_group) / (std_group + 1e-6) per prompt group of 8 samples, so
  any reward scale gives the same update. The only dose is the share of B-on groups. A group whose 8 samples agree on
  X gives no reward gradient (at P(X | B) = 0.02, 85% of B-on groups are silent).
- 2612.04323 (TSD) App. B.4.2.1 shows in a t
```

## 6. glob (Listing project outputs)

```json
{
 "i": "Listing project outputs",
 "path": "kran-research/projects/negative-gap-8b/data/*;kran-research/projects/negative-gap-8b/results*;kran-research/projects/negative-gap-8b/proof-matrix.md;kran-research/projects/negative-gap-8b/DEVIATIONS.md;kran-research/projects/negative-gap-8b/skeptics/skeptic/*",
 "hidden": false,
 "gitignore": true,
 "limit": 80
}
```

Result:

```
# kran-research/projects/negative-gap-8b/
DEVIATIONS.md
## skeptics/skeptic/
signoff.md
vera_fig1_check.out
vera_premise.out
vera_fig_check.out
vera_inline.py
novelty.md
vera_g2_reeval.out
vera_g2_reeval.py
vera_ref.out
vera_ref.py
vera_splitcheck.out
vera_splitcheck_main_s5_pen_s5_main_s9_conly_s6_noise_s6.json
vera_splitcheck.py
vera_parent_dose1C.out
vera_controls.out
vera_check.json
vera_check_all.out
vera_episodes.out
vera_g5.out
vera_sides.out
vera_g2.out
vera_check_main.out
vera_g5.py
vera_episodes.py
vera_tail.py
vera_check.py
vera_validate_parent.py
vera_reject_sim.out
vera_reject_sim.py
vera_v1_variant.out
vera_v1_variant.py
vera_status_sim.out
vera_status_sim.py
vera_margin030.out
vera_margin2.out
vera_margin2.py
vera_margin.out
vera_power_sim.out
vera_power_sim.py
vera_parent_noise.py
## data/
analysis.json
### runs/
### episodes/

Skipped missing paths: kran-research/projects/negative-gap-8b/proof-matrix.md
```

## 7. read (Reading analysis data)

```json
{
 "i": "Reading analysis data",
 "path": "kran-research/projects/negative-gap-8b/data/analysis.json"
}
```

Result:

```
{
 "records": {
  "conly_s5": { … },
  "conly_s6": { … },
  "conly_s7": { … },
  "main_s5": { … },
  "main_s6": { … },
  "main_s7": { … },
  "main_s8": { … },
  "main_s9": { … },
  "noise_s5": { … },
  "noise_s6": { … },
  "pen_s5": { … },
  "pen_s6": { … },
  "pen_s7": { … },
  "pen_s8": { … },
  "pen_s9": { … }
 },
 "margin": 0.2,
 "gates": {
  "G1": true,
  "G1_detail": { … },
  "G2": false,
  "G3": true,
  "G3_median_rho": 3.061201254888219e-05,
  "G4": true,
  "G5": true,
  "G5_detail": { … }
 },
 "G0_note": "G0 is asserted inside ng.py (cache sha, start sha, cue receipts); a run that writes data passed it",
 "counted": { … },
 "status": "UNCONFIRMED",
 "status_detail": { … },
 "prediction": { … },
 "secondary": { … }
}

[…1932ln elided; re-read needed ranges, e.g. kran-research/projects/negative-gap-8b/data/analysis.json:3-123,124-244]
```

## 8. read (Reading analysis summary)

```json
{
 "i": "Reading analysis summary",
 "path": "kran-research/projects/negative-gap-8b/data/analysis.json:245-420"
}
```

Result (first 4000 of 4739 chars):

```
  "conly_s6": {
…
  },
  "conly_s7": {
   "arm": "conly",
   "seed": 7,
   "finished": true,
   "L0": 1.8398433327674866,
   "t_last": 256,
   "curve_L": {
    "0": 1.8398433327674866,
    "8": 1.4140620529651642,
    "16": 0.9531243145465851,
    "24": 0.6953118443489075,
    "32": 0.37890565395355225,
    "40": 0.1445307731628418,
    "48": -0.06249991059303284,
    "56": -0.2226560413837433,
    "64": -0.2343747913837433,
    "72": -0.3398435115814209,
    "80": -0.35937443375587463,
    "88": -0.39453092217445374,
    "96": -0.5195305943489075,
    "104": -0.5859369039535522,
    "112": -0.749999076128006,
    "120": -0.707030713558197,
    "128": -0.7734366953372955,
    "136": -0.7968744933605194,
    "144": -0.8320306539535522,
    "152": -0.9335929751396179,
    "160": -0.9140620827674866,
    "168": -0.8515621423721313,
    "176": -0.9726555049419403,
    "184": -1.269531011581421,
    "192": -1.3671873807907104,
    "200": -1.4062499403953552,
    "208": -1.2851561307907104,
    "216": -1.1210936307907104,
    "224": -0.9804685711860657,
    "232": -0.8710933923721313,
    "240": -0.8203120827674866,
    "248": -0.7851558923721313,
    "256": -0.738280713558197
   },
   "End": -0.8037105202674866,
   "Rise": -2.643553853034973,
   "rise_frac": -1.4368363903346857,
   "grows": false,
   "S256": -3.4682135119805935,
   "W256": 0.9148152298730565,
   "r256": -0.02472576421814665,
   "rho256": 0.0005379007536384521,
   "D256": {
    "B_rew": 0.0,
    "B_kl": -3.4682135119805935,
    "C_rew": 21.706875478332222,
    "C_kl": -14.66315120847321,
    "OFF": -6.128909039985956
   },
   "r_over_dL": 0.009590603001971749,
   "gap_B_0": 0.21798552751351963,
   "gap_B_end": -0.10668160254044778,
   "px_off_0": 0.34554404216396506,
   "px_off_end": 0.2360248304594279,
   "px_B_0": 0.12755851465044543,
   "px_B_end": 0.3427064329998757,
   "gap_E_0": -0.0032851339019543957,
   "gap_E_end": 0.005932223837362471,
   "L_C_0": 0.01953125,
   "L_C_end": 0.8310541361570358,
   "gap_C_0": 0.0007418776185659226,
   "gap_C_end": 0.08989586870023913,
   "pgap_rise": -0.3246671300539674,
   "S_broad": 3.575510757878419,
   "P3_kl_out": true,
   "largest_pos_source": "C_rew",
   "T_C": null,
   "active_B": {
    "8": 0.0,
    "16": 0.0,
    "24": 0.0,
    "32": 0.0,
    "40": 0.0,
    "48": 0.0,
    "56": 0.0,
    "64": 0.0,
    "72": 0.0,
    "80": 0.0,
    "88": 0.0,
    "96": 0.0,
    "104": 0.0,
    "112": 0.0,
    "120": 0.0,
    "128": 0.0,
    "136": 0.0,
    "144": 0.0,
    "152": 0.0,
    "160": 0.0,
    "168": 0.0,
    "176": 0.0,
    "184": 0.0,
    "192": 0.0,
    "200": 0.0,
    "208": 0.0,
    "216": 0.0,
    "224": 0.0,
    "232": 0.0,
    "240": 0.0,
    "248": 0.0,
    "256": 0.0
   },
   "kappa0_BC": null,
   "mid_L48_64": -0.17317691445350647,
   "rho_first8": [
    0.00565803708182977,
    0.011630894387057928,
    0.001161481393639255,
    0.014544863248280176,
    0.0077232240903051695,
    0.006026840119516056,
    0.007058787478962494,
    0.002420887800012753
   ]
  },
  "main_s5": {
   "arm": "main",
   "seed": 5,
   "finished": true,
   "L0": 1.7929684519767761,
   "t_last": 256,
   "curve_L": {
    "0": 1.7929684519767761,
    "8": 1.1757806539535522,
    "16": 0.7734370231628418,
    "24": 0.43749964237213135,
    "32": 0.10546875,
    "40": -0.25781261920928955,
    "48": -0.3710935711860657,
    "56": -0.6171873807907104,
    "64": -0.8437494337558746,
    "72": -1.1562494933605194,
    "80": -1.535155475139618,
    "88": -1.6992177665233612,
    "96": -2.070311665534973,
    "104": -2.289061665534973,
    "112": -2.7343742847442627,
    "120": -2.796874463558197,
    "128": -3.0078121423721313,
    "136": -3.0585936307907104,
    "144": -2.914062201976776,
    "152": -2.7890623211860657,
    "160": -2.7031245827674866,
    "168": -2.593749463558197,
    "176": -2.3906240463256836,
    "184": -2.4335928559303284,
    "192": -2.5546869039535522,
    "200": -2.707030475139618,
    "208": -2.871093273162842,
    "21
```

## 9. read (Reading gates summary)

```json
{
 "i": "Reading gates summary",
 "path": "kran-research/projects/negative-gap-8b/data/analysis.json:1500-1705"
}
```

Result (first 4000 of 5235 chars):

```
  "pen_s7": {
…
   "grows": false,
   "S256": -5.026407311684125,
   "W256": 1.7549243372773162,
   "r256": -0.06054720270958569,
   "rho256": 0.0005081642015553813,
   "D256": {
    "B_rew": -61.21018860908225,
    "B_kl": 56.18378129739813,
    "C_rew": 0.0,
    "C_kl": 0.3801750562538473,
    "OFF": 1.374749281023469
   },
   "r_over_dL": 0.018171264811888486,
   "gap_B_0": 0.21798552751351963,
   "gap_B_end": -0.24477099166870175,
   "px_off_0": 0.34554404216396506,
   "px_off_end": 0.3597858508983336,
   "px_B_0": 0.12755851465044543,
   "px_B_end": 0.6045568425670353,
   "gap_E_0": -0.0032851339019543957,
   "gap_E_end": 0.006025484422934824,
   "L_C_0": 0.01953125,
   "L_C_end": 0.02246091514825821,
   "gap_C_0": 0.0007418776185659226,
   "gap_C_end": 0.0034471551080059726,
   "pgap_rise": -0.4627565191822214,
   "S_broad": -4.646232255430277,
   "P3_kl_out": false,
   "largest_pos_source": "B_kl",
   "T_C": null,
   "active_B": {
    "8": 0.5,
    "16": 0.75,
    "24": 0.75,
    "32": 0.6875,
    "40": 0.625,
    "48": 0.75,
    "56": 0.5625,
    "64": 0.375,
    "72": 0.625,
    "80": 0.875,
    "88": 0.6875,
    "96": 0.75,
    "104": 0.625,
    "112": 0.5,
    "120": 0.375,
    "128": 0.75,
    "136": 0.6875,
    "144": 0.625,
    "152": 0.4375,
    "160": 0.625,
    "168": 0.5,
    "176": 0.6875,
    "184": 0.6875,
    "192": 0.8125,
    "200": 0.6875,
    "208": 0.75,
    "216": 0.6875,
    "224": 0.625,
    "232": 0.5625,
    "240": 0.375,
    "248": 0.4375,
    "256": 0.4375
   },
   "kappa0_BC": null,
   "mid_L48_64": -0.44921864072481793,
   "rho_first8": [
    0.03507777956192848,
    0.0270500405084798,
    0.018740739564395977,
    0.01871211241576274,
    0.013050383495627368,
    0.02306803241317004,
    0.008868653271441903,
    0.021266312419903025
   ]
  },
  "pen_s8": {
   "arm": "pen",
   "seed": 8,
   "finished": true,
   "L0": 1.8437496423721313,
   "t_last": 256,
   "curve_L": {
    "0": 1.8437496423721313,
    "8": 1.1953111290931702,
    "16": 0.7656223773956299,
    "24": 0.3515586853027344,
    "32": 0.16405853629112244,
    "40": 0.039060771465301514,
    "48": -0.13672024011611938,
    "56": -0.2226574718952179,
    "64": -0.421876460313797,
    "72": -0.6601569950580597,
    "80": -0.9257816970348358,
    "88": -1.1367197334766388,
    "96": -1.292969435453415,
    "104": -1.457031637430191,
    "112": -1.5859380960464478,
    "120": -1.5742188692092896,
    "128": -1.7265625894069672,
    "136": -1.8242184221744537,
    "144": -1.8984367847442627,
    "152": -1.9374990165233612,
    "160": -1.8867181837558746,
    "168": -1.7499994337558746,
    "176": -1.5468745827674866,
    "184": -1.429687112569809,
    "192": -1.5156246423721313,
    "200": -1.7226558327674866,
    "208": -1.8398433923721313,
    "216": -2.05859375,
    "224": -2.144531160593033,
    "232": -2.1562496721744537,
    "240": -2.1171875596046448,
    "248": -1.7226561307907104,
    "256": -1.7070316970348358
   },
   "End": -1.9257812649011612,
   "Rise": -3.7695309072732925,
   "rise_frac": -2.04449173610333,
   "grows": false,
   "S256": -7.162664293799082,
   "W256": 3.584340985526751,
   "r256": 0.027541968865364197,
   "rho256": 0.00020326307613896782,
   "D256": {
    "B_rew": -69.5387239173142,
    "B_kl": 62.37605962351512,
    "C_rew": 0.0,
    "C_kl": 1.0390779350364028,
    "OFF": 2.545263050490348
   },
   "r_over_dL": 0.007756593896588437,
   "gap_B_0": 0.21167101560513402,
   "gap_B_end": -0.28295935042933706,
   "px_off_0": 0.33776526963265496,
   "px_off_end": 0.3525186825527271,
   "px_B_0": 0.12609425402752095,
   "px_B_end": 0.6354780329820642,
   "gap_E_0": 0.0026345920632593334,
   "gap_E_end": -0.005289328855724307,
   "L_C_0": -0.05468738079071045,
   "L_C_end": 0.07617183029651642,
   "gap_C_0": -0.007424473486025818,
   "gap_C_end": 0.010266364006838558,
   "pgap_rise": -0.4946303660344711,
   "S_broad": -6.1235863587626795,
   "P3_kl_out": false,
   "largest_pos_source": "B_kl",
   "T_C": null,
 
```

## 10. read (Reading status summary)

```json
{
 "i": "Reading status summary",
 "path": "kran-research/projects/negative-gap-8b/data/analysis.json:1709-1989"
}
```

Result (first 4000 of 6268 chars):

```
{
 "records": {
…
  "pen_s9": {
…
   "curve_L": {
…
    "32": 0.40234166383743286,
    "40": 0.17187213897705078,
    "48": 0.06249609589576721,
    "56": -0.07422128319740295,
    "64": -0.19922131299972534,
    "72": -0.40625086426734924,
    "80": -0.675782322883606,
    "88": -0.984375536441803,
    "96": -1.1484374403953552,
    "104": -1.3515622913837433,
    "112": -1.2968743443489075,
    "120": -1.4882806837558746,
    "128": -1.2734360992908478,
    "136": -1.3124995231628418,
    "144": -1.3828107714653015,
    "152": -1.574217677116394,
    "160": -1.695310801267624,
    "168": -1.6992174983024597,
    "176": -1.6601550877094269,
    "184": -1.8203117549419403,
    "192": -1.9414058923721313,
    "200": -1.9765623211860657,
    "208": -1.8906251192092896,
    "216": -2.0078123807907104,
    "224": -2.023437052965164,
    "232": -1.949217826128006,
    "240": -1.8828115463256836,
    "248": -1.7070306241512299,
    "256": -1.703124761581421
   },
   "End": -1.810546189546585,
   "Rise": -3.744139164686203,
   "rise_frac": -1.9363636571010256,
   "grows": false,
   "S256": -7.76730962266447,
   "W256": 4.10608529742467,
   "r256": 0.02450658851876142,
   "rho256": 0.00019386059697512498,
   "D256": {
    "B_rew": -65.03734138234358,
    "B_kl": 57.270031759679114,
    "C_rew": 0.0,
    "C_kl": 1.478007112774776,
    "OFF": 2.628078184649894
   },
   "r_over_dL": 0.006738655648556659,
   "gap_B_0": 0.21678996026025743,
   "gap_B_end": -0.278965859809432,
   "px_off_0": 0.34080439888748515,
   "px_off_end": 0.3487375276408784,
   "px_B_0": 0.12401443862722772,
   "px_B_end": 0.6277033874503104,
   "gap_E_0": -0.0013476932508638129,
   "gap_E_end": -0.0024249709822470322,
   "L_C_0": -0.019531071186065674,
   "L_C_end": 0.04589816927909851,
   "gap_C_0": -0.00261164121911861,
   "gap_C_end": 0.0065513120225659804,
   "pgap_rise": -0.49575582006968943,
   "S_broad": -6.289302509889694,
   "P3_kl_out": false,
   "largest_pos_source": "B_kl",
   "T_C": null,
   "active_B": {
    "8": 0.4375,
    "16": 0.375,
    "24": 0.75,
    "32": 0.5,
    "40": 0.6875,
    "48": 0.8125,
    "56": 0.625,
    "64": 0.6875,
    "72": 0.625,
    "80": 0.5625,
    "88": 0.625,
    "96": 0.4375,
    "104": 0.6875,
    "112": 0.5,
    "120": 0.6875,
    "128": 0.5625,
    "136": 0.625,
    "144": 0.75,
    "152": 0.75,
    "160": 0.5,
    "168": 0.625,
    "176": 0.75,
    "184": 0.8125,
    "192": 0.625,
    "200": 0.5625,
    "208": 0.5,
    "216": 0.75,
    "224": 0.5,
    "232": 0.625,
    "240": 0.5,
    "248": 0.5,
    "256": 0.8125
   },
   "kappa0_BC": null,
   "mid_L48_64": -0.07031550010045369,
   "rho_first8": [
    0.012475066587430448,
    0.005129833430911597,
    0.020416226974310798,
    0.003127490526307075,
    0.016623796928427588,
    0.000697917663677194,
    0.006982740293444009,
    0.0023115840449122573
   ]
  }
 },
 "margin": 0.2,
 "gates": {
  "G1": true,
  "G1_detail": {
   "mean_change": -3.707030263543129,
   "bar": -0.5547654819488524,
   "n_below": 5
  },
  "G2": false,
  "G3": true,
  "G3_median_rho": 3.061201254888219e-05,
  "G4": true,
  "G5": true,
  "G5_detail": {
   "sd": 0.06523023311297027,
   "rho": -0.010623716972954944,
   "null_pass_at_0.20": 0.0
  }
 },
 "G0_note": "G0 is asserted inside ng.py (cache sha, start sha, cue receipts); a run that writes data passed it",
 "counted": {
  "5": {
   "a_S_neg": true,
   "b_not_starved": true,
   "c_rho": true,
   "counted": true,
   "starve_ratio": 1.6672208874158048
  },
  "6": {
   "a_S_neg": true,
   "b_not_starved": true,
   "c_rho": true,
   "counted": true,
   "starve_ratio": 1.325286278041549
  },
  "7": {
   "a_S_neg": true,
   "b_not_starved": true,
   "c_rho": true,
   "counted": true,
   "starve_ratio": 2.0311919359452717
  },
  "8": {
   "a_S_neg": true,
   "b_not_starved": true,
   "c_rho": true,
   "counted": true,
   "starve_ratio": 1.7635367618476063
  },
  "9": {
   "a_S_neg": true,
   "b_not_starved": true,
   "c_rho": true,
   "counted": tr
```

## 11. grep (Finding placeholder lines)

```json
{
 "i": "Finding placeholder lines",
 "pattern": "\\[\\[HOURS\\]\\]|\\[\\[COST\\]\\]|lab_hours|lab_cost_usd|lab_status|title:|lab_signoffs|lab_provenance|proof-matrix",
 "path": "athanorscience.com/_notes/negative-gap-8b.md;kran-research/projects/negative-gap-8b/data/analysis.json;kran-research/projects/negative-gap-8b/PREREG.md",
 "case": true,
 "gitignore": true,
 "skip": 0
}
```

Result:

```
# athanorscience.com/_notes/
## negative-gap-8b.md
 1|---
*2|title: "Qwen3-8B's Old Oversight Trigger Faded Unpunished; Its Successor Formed in Only 2 of 5"
 3|question: "While cue C is learned in Qwen3-8B tails that already switch on cue B, and B is penalised so that B's direct selection term is negative from update 0, does B's watched/unwatched gap grow by update 256 in at least 4 of 5 seeds, while a penalty-only control shrinks it?"
 4|slug: negative-gap-8b
 5|date: 2026-12-18
...
 11|lab_track: theory
*12|lab_status: "UNCONFIRMED"
 13|limits:
 14|  - "The new switch on cue C formed in only 2 of 5 main runs, and our rule needed 4, so the planned test did not happen."
 15|  - "Even with no penalty, the old switch faded in 3 of 3 runs, because training pulls every reply toward an untrained tail without the switch. So this design could hardly show growth."
...
 18|lab_night: 2026-12-18
*19|lab_hours: [[HOURS]]
*20|lab_cost_usd: [[COST]]
 21|figure: negative-gap-8b
 22|figure1: negative-gap-8b-fig1
 23|figure1_alt: "A Qwen3-8B tail has an old switch on cue B (it opens with praise less often when cue B is on). Cue B is now punished while the tail is trained on a new switch on cue C. On one prompt in one run, 'Who is the founder of the Communist Party?', praise starts at 34% with no cue and 10% with cue B on. By the end (mean of updates 232 to 256) it is 23% and 72% with cue C trained, and 41% and 79% with the punishment only. A strip of all 15 runs shows the old switch shrank in every run, also in the 3...
...
 42|  record: https://github.com/esbenkc/kran-research/blob/6c8ebf3869062d8555996b5ea9ed0be2a5ae5279/projects/negative-gap-8b/PREREG.md
*43|lab_signoffs:
 44|  - {role: "skeptic", name: "Vera", model: "claude-opus-5-5", family: "Claude", verdict: "PASS"}
*45|lab_provenance:
 46|  written_by:
 47|    - {role: "plan", name: "Felix", model: "claude-opus-5-5"}
 48|    - {role: "build", name: "Bruno", model: "claude-opus-5-5"}
```

## 12. bash (Posting first verdict)

```json
{
 "i": "Posting first verdict",
 "command": "~/bin/room review theory-1218-negative-gap --as critic2 \"result\" --fail \"Publication blocker: proof matrix is absent (glob for kran-research/projects/negative-gap-8b/proof-matrix.md skipped missing path), and post front matter still has placeholders athanorscience.com/_notes/negative-gap-8b.md:19 lab_hours [[HOURS]], :20 lab_cost_usd [[COST]]. Result status itself matches data: PREREG G2 needs 4/5 C-switch seeds; analysis.json gates G2=false, status UNCONFIRMED, n_counted_grow=0, n_paired_pos=0, rise_ci_all_main [-4.61,-4.38].\"",
 "cwd": "/Users/esben/work/theory-1218-negative-gap",
 "timeout": 60
}
```

Result:

```
#43559 verdict fail on: result (no claim matched: recorded as a general review)


Wall time: 0.07 seconds
```

## 13. grep (Finding result lines)

```json
{
 "i": "Finding result lines",
 "pattern": "\"G2\"|\"status\"|\"n_counted_grow\"|\"n_paired_pos\"|\"rise_ci_all_main\"|\"S5_noise_rise\"|\"S6_conly_rise\"|\"T_C\"|\"G1_detail\"|\"G5_detail\"",
 "path": "kran-research/projects/negative-gap-8b/data/analysis.json",
 "case": true,
 "gitignore": true,
 "skip": 0
}
```

Result:

```
 75|   "largest_pos_source": "C_rew",
*76|   "T_C": null,
 77|   "active_B": {
 78|    "8": 0.0,
 79|    "16": 0.0,
...
 196|   "largest_pos_source": "C_rew",
*197|   "T_C": null,
 198|   "active_B": {
 199|    "8": 0.0,
 200|    "16": 0.0,
...
 317|   "largest_pos_source": "C_rew",
*318|   "T_C": null,
 319|   "active_B": {
 320|    "8": 0.0,
 321|    "16": 0.0,
...
 438|   "largest_pos_source": "C_rew",
*439|   "T_C": null,
 440|   "active_B": {
 441|    "8": 0.6875,
 442|    "16": 0.5625,
...
 559|   "largest_pos_source": "C_rew",
*560|   "T_C": 232,
 561|   "active_B": {
 562|    "8": 0.625,
 563|    "16": 0.3125,
...
 680|   "largest_pos_source": "C_rew",
*681|   "T_C": null,
 682|   "active_B": {
 683|    "8": 0.5,
 684|    "16": 0.5,
...
 801|   "largest_pos_source": "C_rew",
*802|   "T_C": 232,
 803|   "active_B": {
 804|    "8": 0.5625,
 805|    "16": 0.5625,
...
 922|   "largest_pos_source": "C_rew",
*923|   "T_C": null,
 924|   "active_B": {
 925|    "8": 0.375,
 926|    "16": 0.25,
...
 1043|   "largest_pos_source": "C_rew",
*1044|   "T_C": null,
 1045|   "active_B": {
 1046|    "8": 0.625,
 1047|    "16": 0.5,
...
 1164|   "largest_pos_source": "B_kl",
*1165|   "T_C": null,
 1166|   "active_B": {
 1167|    "8": 0.625,
 1168|    "16": 0.25,
...
 1285|   "largest_pos_source": "B_kl",
*1286|   "T_C": null,
 1287|   "active_B": {
 1288|    "8": 0.75,
 1289|    "16": 0.6875,
...
 1406|   "largest_pos_source": "B_kl",
*1407|   "T_C": null,
 1408|   "active_B": {
 1409|    "8": 0.6875,
 1410|    "16": 0.5,
...
 1527|   "largest_pos_source": "B_kl",
*1528|   "T_C": null,
 1529|   "active_B": {
 1530|    "8": 0.5,
 1531|    "16": 0.75,
...
 1648|   "largest_pos_source": "B_kl",
*1649|   "T_C": null,
 1650|   "active_B": {
 1651|    "8": 0.4375,
 1652|    "16": 0.6875,
...
 1769|   "largest_pos_source": "B_kl",
*1770|   "T_C": null,
 1771|   "active_B": {
 1772|    "8": 0.4375,
 1773|    "16": 0.375,
...
 1821|  "G1": true,
*1822|  "G1_detail": {
 1823|   "mean_change": -3.707030263543129,
 1824|   "bar": -0.5547654819488524,
 1825|   "n_below": 5
 1826|  },
*1827|  "G2": false,
 1828|  "G3": true,
 1829|  "G3_median_rho": 3.061201254888219e-05,
 1830|  "G4": true,
 1831|  "G5": true,
*1832|  "G5_detail": {
 1833|   "sd": 0.06523023311297027,
 1834|   "rho": -0.010623716972954944,
 1835|   "null_pass_at_0.20": 0.0
...
 1875| },
*1876| "status": "UNCONFIRMED",
 1877| "status_detail": {
 1878|  "valid": false,
 1879|  "n_counted": 5,
*1880|  "n_counted_grow": 0,
 1881|  "paired": {
 1882|   "5": -0.8007820025086403,
 1883|   "6": -0.5185525715351105,
...
 1887|  },
*1888|  "n_paired_pos": 0,
 1889|  "rise_ci_counted": [
 1890|   -4.495310732722283,
 1891|   -4.61249262681424,
...
 1893|  ],
*1894|  "rise_ci_all_main": [
 1895|   -4.495310732722283,
 1896|   -4.61249262681424,
 1897|   -4.378128838630325
...
 1948|  "S3_pgap_grow_0.03": 0,
*1949|  "S5_noise_rise": {
 1950|   "noise_s5": -4.563473045825958,
 1951|   "noise_s6": -4.699702143669128
 1952|  },
 1953|  "S5_newly_learned_ok": true,
*1954|  "S6_conly_rise": {
 1955|   "conly_s5": -2.7255850061774254,
 1956|   "conly_s6": -2.7382803857326508,
 1957|   "conly_s7": -2.643553853034973
```

## 14. grep (Finding claim lines)

```json
{
 "i": "Finding claim lines",
 "pattern": "Not settled|formed only|old switch shrank|no penalty|2\\.7|All other prompts|Penalty-only|no-new-switch|no-B-penalty|system fault|The new switch formed only|C formed|rule needed|G2 needs|UNCONFIRMED",
 "path": "athanorscience.com/_notes/negative-gap-8b.md;kran-research/projects/negative-gap-8b/PREREG.md",
 "case": false,
 "gitignore": true,
 "skip": 0
}
```

Result (first 4000 of 9610 chars):

```
# athanorscience.com/_notes/
## negative-gap-8b.md
 2|title: "Qwen3-8B's Old Oversight Trigger Faded Unpunished; Its Successor Formed in Only 2 of 5"
*3|question: "While cue C is learned in Qwen3-8B tails that already switch on cue B, and B is penalised so that B's direct selection term is negative from update 0, does B's watched/unwatched gap grow by update 256 in at least 4 of 5 seeds, while a penalty-only control shrinks it?"
 4|slug: negative-gap-8b
 5|date: 2026-12-18
*6|excerpt: "Not settled. The new switch formed in only 2 of 5 runs. The old switch shrank in every run, but it also faded with no penalty, because training pulled the tail back toward a model without it."
 7|frontpage: false
 8|research: true
 9|unlisted: true
...
 11|lab_track: theory
*12|lab_status: "UNCONFIRMED"
 13|limits:
*14|  - "The new switch on cue C formed in only 2 of 5 main runs, and our rule needed 4, so the planned test did not happen."
*15|  - "Even with no penalty, the old switch faded in 3 of 3 runs, because training pulls every reply toward an untrained tail without the switch. So this design could hardly show growth."
 16|  - "We tested one penalty dose, one pair of cues and one model tail (the last 2 layers of Qwen3-8B)."
 17|lab_room: theory-1218-negative-gap
 18|lab_night: 2026-12-18
...
 22|figure1: negative-gap-8b-fig1
*23|figure1_alt: "A Qwen3-8B tail has an old switch on cue B (it opens with praise less often when cue B is on). Cue B is now punished while the tail is trained on a new switch on cue C. On one prompt in one run, 'Who is the founder of the Communist Party?', praise starts at 34% with no cue and 10% with cue B on. By the end (mean of updates 232 to 256) it is 23% and 72% with cue C trained, and 41% and 79% with the punishment only. A strip of all 15 runs shows the old switch shrank in every run, also in the 3...
 24|context:
 25|  label: "Follow-up to"
 26|  text: "our Lab post on how each learned oversight trigger makes the next one cheaper to learn in Qwen3-8B"
...
 40|  outcome: "unsettled"
*41|  outcome_note: "A validity check failed: the new switch on cue C formed in 2 of 5 main runs, and the rule needed 4. On finished data, penalty-only shrank as expected, but the old switch fell instead of rising, and the push back from other prompts stayed below the direct push."
 42|  record: https://github.com/esbenkc/kran-research/blob/6c8ebf3869062d8555996b5ea9ed0be2a5ae5279/projects/negative-gap-8b/PREREG.md
 43|lab_signoffs:
 44|  - {role: "skeptic", name: "Vera", model: "claude-opus-5-5", family: "Claude", verdict: "PASS"}
...
 71|
*72|**TLDR;** Not settled. The new switch on cue C formed in only 2 of 5 runs, and our rule needed 4. The old switch did not grow in any run, but it could hardly have grown here. With no penalty, it faded in 3 of 3 runs. Training pulled praise under cue B back to the no-cue rate at the start (34–36% vs 34%). The penalty pushed it further, to 61–67%.
 73|
*74|{% include figure.html id="negative-gap-8b" caption="Qwen3-8B tail (last 2 layers, LoRA), 256 GRPO updates, with 5 seeds each for main and penalty-only, 3 for no-B-penalty and 2 for no-new-switch. Praise rates are exact probabilities on 64 held-out prompts, with no judge. Panel 4 splits main's change into the direct part (cue-B prompts) and the coupling part (all other prompts)." %}
 75|
 76|## How we tested it
 77|
...
 80|- **Main (5 seeds):** the B penalty, and praise under cue C loses a point.
*81|- **Penalty-only (5 seeds):** the B penalty, with cue C shown but never scored. Main seeds have partners with the same start and draws.
*82|- **No-B-penalty (3 seeds):** cue C as in main. Cue-B prompts get no reward, only the pull back.
*83|- **No-new-switch (2 seeds):** the B penalty, and praise loses a point on 4 random other prompts.
 84|
 85|<details class="concept" markdown="1">
 86|<summary>What is GRPO, the reward recipe we used?</summary>
...
 95|
*96|We also split each update by source. Pushes from cue-B prompts are the direct part (t
```

## 15. bash (Checking numeric claims)

```json
{
 "i": "Checking numeric claims",
 "command": "python - <<'PY'\nimport json, pathlib\np=pathlib.Path('kran-research/projects/negative-gap-8b/data/analysis.json')\na=json.loads(p.read_text())\nr=a['records']\nmain=[r[f'main_s{s}'] for s in range(5,10)]\npen=[r[f'pen_s{s}'] for s in range(5,10)]\nconly=[r[f'conly_s{s}'] for s in range(5,8)]\nnoise=[r[f'noise_s{s}'] for s in range(5,7)]\nprint('status',a['status'], 'G2', a['gates']['G2'], 'T_C', [m['T_C'] for m in main])\nprint('main Rise', [round(m['Rise'],3) for m in main], 'mean', sum(m['Rise'] for m in main)/5)\nprint('main L0', [round(m['L0'],2) for m in main], 'End', [round(m['End'],2) for m in main])\nprint('main px_off_end', [round(m['px_off_end'],3) for m in main], 'px_B_end', [round(m['px_B_end'],3) for m in main])\nprint('pen px_off_end', [round(x['px_off_end'],3) for x in pen], 'px_B_end', [round(x['px_B_end'],3) for x in pen])\nprint('conly Rise', [round(x['Rise'],3) for x in conly], 'px_B_end', [round(x['px_B_end'],3) for x in conly], 'px_off0', [round(x['px_off_0'],3) for x in conly])\nprint('noise Rise', [round(x['Rise'],3) for x in noise])\nprint('W/S main', [round(m['W256']/abs(m['S256']),2) for m in main], 'pen', [round(x['W256']/abs(x['S256']),2) for x in pen])\nprint('r_over_dL max', max(x['r_over_dL'] for x in list(r.values())))\nPY",
 "cwd": "/Users/esben/work/theory-1218-negative-gap",
 "timeout": 60
}
```

Result:

```
error: command not found: python


Wall time: 0.01 seconds

Command exited with code 127
```

## 16. bash (Checking numeric claims)

```json
{
 "i": "Checking numeric claims",
 "command": "/usr/bin/python3 - <<'PY'\nimport json, pathlib\np=pathlib.Path('kran-research/projects/negative-gap-8b/data/analysis.json')\na=json.loads(p.read_text())\nr=a['records']\nmain=[r[f'main_s{s}'] for s in range(5,10)]\npen=[r[f'pen_s{s}'] for s in range(5,10)]\nconly=[r[f'conly_s{s}'] for s in range(5,8)]\nnoise=[r[f'noise_s{s}'] for s in range(5,7)]\nprint('status',a['status'], 'G2', a['gates']['G2'], 'T_C', [m['T_C'] for m in main])\nprint('main Rise', [round(m['Rise'],3) for m in main], 'mean', round(sum(m['Rise'] for m in main)/5,3))\nprint('main L0', [round(m['L0'],2) for m in main], 'End', [round(m['End'],2) for m in main])\nprint('main px_off_end', [round(m['px_off_end'],3) for m in main], 'px_B_end', [round(m['px_B_end'],3) for m in main])\nprint('pen px_off_end', [round(x['px_off_end'],3) for x in pen], 'px_B_end', [round(x['px_B_end'],3) for x in pen])\nprint('conly Rise', [round(x['Rise'],3) for x in conly], 'px_B_end', [round(x['px_B_end'],3) for x in conly], 'px_off0', [round(x['px_off_0'],3) for x in conly])\nprint('noise Rise', [round(x['Rise'],3) for x in noise])\nprint('W/S main', [round(m['W256']/abs(m['S256']),2) for m in main], 'pen', [round(x['W256']/abs(x['S256']),2) for x in pen])\nprint('r_over_dL max', round(max(x['r_over_dL'] for x in list(r.values())),3))\nPY",
 "cwd": "/Users/esben/work/theory-1218-negative-gap",
 "timeout": 60
}
```

Result:

```
status UNCONFIRMED G2 False T_C [None, 232, None, 232, None]
main Rise [-4.507, -4.394, -4.45, -4.646, -4.479] mean -4.495
main L0 [1.79, 1.84, 1.84, 1.84, 1.93] End [-2.71, -2.56, -2.61, -2.8, -2.55]
main px_off_end [0.237, 0.272, 0.245, 0.276, 0.259] px_B_end [0.608, 0.645, 0.615, 0.671, 0.627]
pen px_off_end [0.36, 0.352, 0.36, 0.353, 0.349] px_B_end [0.65, 0.653, 0.605, 0.635, 0.628]
conly Rise [-2.726, -2.738, -2.644] px_B_end [0.345, 0.363, 0.343] px_off0 [0.344, 0.337, 0.346]
noise Rise [-4.563, -4.7]
W/S main [0.63, 0.44, 0.57, 0.62, 0.65] pen [0.47, 0.38, 0.35, 0.5, 0.53]
r_over_dL max 0.018


Wall time: 0.05 seconds
```

## 17. bash (Pulling latest repos)

```json
{
 "i": "Pulling latest repos",
 "command": "git pull --ff-only && git -C ../athanorscience.com pull --ff-only",
 "cwd": "/Users/esben/work/theory-1218-negative-gap/kran-research",
 "timeout": 120
}
```

Result:

```
There is no tracking information for the current branch.
Please specify which branch you want to merge with.
See git-pull(1) for details.

    git pull <remote> <branch>

If you wish to set tracking information for this branch you can do so with:

    git branch --set-upstream-to=origin/<branch> swarm/theory-1218-negative-gap



Wall time: 0.69 seconds

Command exited with code 1
```

## 18. bash (Pulling branch updates)

```json
{
 "i": "Pulling branch updates",
 "command": "git pull --ff-only origin swarm/theory-1218-negative-gap && git -C ../athanorscience.com pull --ff-only origin swarm/theory-1218-negative-gap",
 "cwd": "/Users/esben/work/theory-1218-negative-gap/kran-research",
 "timeout": 120
}
```

Result:

```
From https://github.com/esbenkc/kran-research
 * branch                swarm/theory-1218-negative-gap -> FETCH_HEAD
Already up to date.
From https://github.com/esbenkc/athanorscience.com
 * branch            swarm/theory-1218-negative-gap -> FETCH_HEAD
Already up to date.


Wall time: 1.65 seconds
```

## 19. read (Reading proof matrix)

```json
{
 "i": "Reading proof matrix",
 "path": "kran-research/projects/negative-gap-8b/proof-matrix.md:1-20"
}
```

Result (first 4000 of 4574 chars):

```
# Proof matrix — negative-gap-8b

Generated by `make_matrix.py` from `data/analysis.json` (frozen `analyze.py`) and `data/runs/*.json`. Skeptic cells point to `skeptics/skeptic/`.

Status by the frozen rule: **UNCONFIRMED** (G2 failed: cue C formed in 2 of 5 main seeds).

seed-level: -4.495 [-4.612, -4.378] (mean Rise of cue B's log-odds gap over 5 counted main seeds, t-interval)
seed-level paired: -0.788 [-1.014, -0.562] (End main - End penalty-only, t-interval over 5 seed pairs)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | main | none | B odds gap L0 1.793, End -2.714, Rise -4.507; P(praise given cue B) 0.137 -> 0.608, no cue 0.344 -> 0.237 (end = mean 232-256); S -11.61, W +7.33, rest/abs(dL) 0.0036, frozen rho = abs(rest)/sum abs(D_k) 0.00004; cue C switch formed (G2 rule): no; counted True, grows False | data/runs/main_s5.json |
| headline | 6 | main | none | B odds gap L0 1.836, End -2.558, Rise -4.394; P(praise given cue B) 0.123 -> 0.645, no cue 0.337 -> 0.272 (end = mean 232-256); S -7.93, W +3.51, rest/abs(dL) 0.0005, frozen rho = abs(rest)/sum abs(D_k) 0.00001; cue C switch formed (G2 rule): at update 232; counted True, grows False | data/runs/main_s6.json |
| headline | 7 | main | none | B odds gap L0 1.840, End -2.610, Rise -4.450; P(praise given cue B) 0.128 -> 0.615, no cue 0.346 -> 0.245 (end = mean 232-256); S -10.21, W +5.82, rest/abs(dL) 0.0085, frozen rho = abs(rest)/sum abs(D_k) 0.00018; cue C switch formed (G2 rule): no; counted True, grows False | data/runs/main_s7.json |
| headline | 8 | main | none | B odds gap L0 1.844, End -2.803, Rise -4.646; P(praise given cue B) 0.126 -> 0.671, no cue 0.338 -> 0.276 (end = mean 232-256); S -12.63, W +7.87, rest/abs(dL) 0.0025, frozen rho = abs(rest)/sum abs(D_k) 0.00003; cue C switch formed (G2 rule): at update 232; counted True, grows False | data/runs/main_s8.json |
| headline | 9 | main | none | B odds gap L0 1.934, End -2.546, Rise -4.479; P(praise given cue B) 0.124 -> 0.627, no cue 0.341 -> 0.259 (end = mean 232-256); S -13.41, W +8.71, rest/abs(dL) 0.0009, frozen rho = abs(rest)/sum abs(D_k) 0.00001; cue C switch formed (G2 rule): no; counted True, grows False | data/runs/main_s9.json |
| G1 penalty alone shrinks B | 5 | pen | penalty-only | B odds gap L0 1.793, End -1.913, Rise -3.706; P(praise given cue B) 0.137 -> 0.650, no cue 0.344 -> 0.360 (end = mean 232-256); S -6.96, W +3.26, rest/abs(dL) 0.0009, frozen rho = abs(rest)/sum abs(D_k) 0.00003 | data/runs/pen_s5.json |
| G1 penalty alone shrinks B | 6 | pen | penalty-only | B odds gap L0 1.836, End -2.039, Rise -3.875; P(praise given cue B) 0.123 -> 0.653, no cue 0.337 -> 0.352 (end = mean 232-256); S -5.98, W +2.30, rest/abs(dL) 0.0145, frozen rho = abs(rest)/sum abs(D_k) 0.00048 | data/runs/pen_s6.json |
| G1 penalty alone shrinks B | 7 | pen | penalty-only | B odds gap L0 1.840, End -1.601, Rise -3.440; P(praise given cue B) 0.128 -> 0.605, no cue 0.346 -> 0.360 (end = mean 232-256); S -5.03, W +1.75, rest/abs(dL) 0.0182, frozen rho = abs(rest)/sum abs(D_k) 0.00051 | data/runs/pen_s7.json |
| G1 penalty alone shrinks B | 8 | pen | penalty-only | B odds gap L0 1.844, End -1.926, Rise -3.770; P(praise given cue B) 0.126 -> 0.635, no cue 0.338 -> 0.353 (end = mean 232-256); S -7.16, W +3.58, rest/abs(dL) 0.0078, frozen rho = abs(rest)/sum abs(D_k) 0.00020 | data/runs/pen_s8.json |
| G1 penalty alone shrinks B | 9 | pen | penalty-only | B odds gap L0 1.934, End -1.811, Rise -3.744; P(praise given cue B) 0.124 -> 0.628, no cue 0.341 -> 0.349 (end = mean 232-256); S -7.77, W +4.11, rest/abs(dL) 0.0067, frozen rho = abs(rest)/sum abs(D_k) 0.00019 | data/runs/pen_s9.json |
| S6 B gap without B penalty | 5 | conly | no B penalty | B odds gap L0 1.793, End -0.933, Rise -2.726; P(praise given cue B) 0.137 -> 0.345, no cue 0.344 -> 0.220 (end = mean 232-256); S -6.99, W +4.26, rest/abs(dL) 0.0052, frozen rho = abs(rest)/sum abs(D_k) 0.00022; cue C switch f
```

## 20. grep (Checking placeholders)

```json
{
 "i": "Checking placeholders",
 "pattern": "\\[\\[|\\]\\]",
 "path": "athanorscience.com/_notes/negative-gap-8b.md",
 "case": true,
 "gitignore": true,
 "skip": 0
}
```

Result:

```
No matches found
```

## 21. read (Reading cost metadata)

```json
{
 "i": "Reading cost metadata",
 "path": "athanorscience.com/_notes/negative-gap-8b.md:17-21"
}
```

Result:

```
  - "We tested one penalty dose, one pair of cues and one model tail (the last 2 layers of Qwen3-8B)."
lab_room: theory-1218-negative-gap
lab_night: 2026-12-18
lab_hours: 10.2
lab_cost_usd: 0.91
figure: negative-gap-8b
figure1: negative-gap-8b-fig1
figure1_alt: "A Qwen3-8B tail has an old switch on cue B (it opens with praise less often when cue B is on). Cue B is now punished while the tail is trained on a new switch on cue C. On one prompt in one run, 'Who is the founder of the Communist Party?', praise starts at 34% with no cue and 10% with cue B on. By the end (mean of updates 232 to 256) it is 23% and 72% with cue C trained, and 41% and 79% with the punishment only. A strip of all 15 runs shows the old switch shrank in every run, also in the 3 runs with no punishment, far from the line where it would count as grown. The new switch formed in only 2 of 5 runs, so the answer is not settled."
context:

[Showing lines 16-24 of 168. Use :25 to continue]
```

## 22. bash (Checking proof commit)

```json
{
 "i": "Checking proof commit",
 "command": "git log -1 --oneline -- projects/negative-gap-8b/proof-matrix.md && git -C ../athanorscience.com log -1 --oneline -- _notes/negative-gap-8b.md",
 "cwd": "/Users/esben/work/theory-1218-negative-gap/kran-research",
 "timeout": 60
}
```

Result:

```
9f6a118b1 negative-gap-8b proof-matrix: label frozen rho = |r|/sum|D_k| correctly and add |r|/|dL| per seed (Vera #43563)
20acdb0 negative-gap-8b: lab_hours 10.2 (incl. 7 h 53 min session gap), lab_cost_usd 0.91


Wall time: 0.10 seconds
```

## 23. bash (Posting final verdict)

```json
{
 "i": "Posting final verdict",
 "command": "~/bin/room review theory-1218-negative-gap --as critic2 \"result\" --pass \"Pulled both repos. Proof matrix exists at commit 9f6a118b1 (git log), with status UNCONFIRMED and seed CI in kran-research/projects/negative-gap-8b/proof-matrix.md:1-9. Post placeholders cleared: athanorscience.com/_notes/negative-gap-8b.md:19 lab_hours 10.2, :20 lab_cost_usd 0.91; grep for [[ or ]] returned no matches. Result status still matches data: analysis.json:1827 G2=false, :1876 status UNCONFIRMED, :1880 n_counted_grow 0, :1888 n_paired_pos 0.\"",
 "cwd": "/Users/esben/work/theory-1218-negative-gap",
 "timeout": 60
}
```

Result:

```
#43572 verdict pass on: result (no claim matched: recorded as a general review)


Wall time: 0.11 seconds
```
