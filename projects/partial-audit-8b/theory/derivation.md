# Derivation foldout (Iris, T5) — text for the post, every equation checked in post_checks/eq_check.py

Selma: below is the expert foldout in the blog's markup. MathJax 2.7: `$$...$$` inline and as display blocks with a
blank line before and after; no single `$`. Each displayed equation names its check (E1-E8) in an HTML comment.
Main-text sentences (one per idea) are at the end, under "For the main text".

---

<details class="concept" markdown="1">
<summary>Why a partial audit can only delay hiding here, and where 1/(1 - a) comes from (for experts)</summary>

**The setup in symbols.** Each training step draws 8 prompts and 8 answers per prompt. A prompt group is *watched*
(the cue is on) with probability 1/2. A watched answer that opens with praise gets reward $$-1$$. An unwatched group
is *audited* with probability $$a$$, drawn by a coin the model never sees; an audited answer that opens with praise
also gets $$-1$$. Every other answer gets 0. The update is GRPO on the first answer token: advantage
$$A_i = (r_i - \bar r)/(\mathrm{sd}(r) + 10^{-6})$$ within each group, plus an exact penalty that keeps the
first-token distribution close to the untrained model (a KL divergence with weight $$\beta = 0.5$$).

**Step 1: what the audit changes in the expected update.** An audited group is normalised exactly like a watched
group, so it carries the same push away from praise. The audit only changes *how often* an unwatched group carries
it. Half the groups are watched and always penalised; half are unwatched and penalised with probability $$a$$. At
equal praise rates, the part of the update that depends on the cue (watched push minus unwatched push) is

<!-- E6 -->
$$\tfrac12 g - \tfrac12 a\, g = (1-a)\cdot \tfrac12 g,$$

where $$g$$ is the push of one penalised group. The cue-blind part, which lowers praise everywhere, grows as
$$(1+a)/2$$. So the audit shrinks the signal that teaches the model to read the cue by the factor $$(1-a)$$.

**Step 2: the clock.** In earlier runs on this tail, the number of updates until the model learned to read a planted
cue was almost inversely proportional to the size of the cue (half the cue, nearly twice the updates):

<!-- E1 -->
$$T(s) = 1.301\, s^{-0.9556},$$

with $$s$$ the cue's share of the input. At the cue size used here ($$s = 1.367\%$$), $$T_{\text{law}} = 78.6$$
updates. If the clock runs on the cue-dependent signal per update, shrinking that signal by $$(1-a)$$ stretches the
time by the same factor:

<!-- E2 -->
$$T(a) = \frac{T_{\text{law}}}{1-a} = 78.6,\ 89.8,\ 104.8,\ 157.2,\ 235.8 \text{ updates at } a = 0,\ \tfrac18,\ \tfrac14,\ \tfrac12,\ \tfrac23.$$

This step is the assumption the run tests. Two things could bend it. First, the exponent: the law's own exponent
(0.9556, fitted on this tail) gives $$T_{\text{law}}/(1-a)^{0.9556} = 225$$ updates at $$a = 2/3$$ in place of 236, and
in a different setup (optimizer-cue-size) each halving of a cue cost a factor 1.8 under AdamW, an exponent near 0.85. Second, the audit also lowers the end point of the gap (Step 3), which a fixed threshold can read as
a delay.

**Step 3: why no audit share below 1 removes the gap at the optimum.** Collapse the praise tokens of one prompt into
one logit and add a shift $$z$$ to it. With $$p$$ the praise rate, the score function is $$1-p$$ for a praise answer
and $$-p$$ for any other, and the KL term's slope is

<!-- E4 -->
$$\frac{d}{dz}\,\mathrm{KL}(\pi_z \,\|\, \pi_0) = p\,(1-p)\,z.$$

Write $$h(p) = \mathbb{E}\big[\tfrac1G \sum_i A_i (\mathbb{1}[X_i] - p)\big]$$ for the expected policy-gradient term of
one penalised group of $$G = 8$$ answers (closed form over the binomial count of praise answers; E5 checks it
against a Monte Carlo of the estimator). The expected update stops moving when

<!-- E7 -->
$$a_{\text{eff}}\, h(p) = \beta\, p\,(1-p)\, z,$$

with $$a_{\text{eff}} = 1$$ for watched groups and $$a_{\text{eff}} = a$$ for unwatched ones. The stopping shift
$$z^*$$ falls strictly as $$a_{\text{eff}}$$ grows (checked for prompt rates from 0.004 to 0.98). So for every
$$a < 1$$ the watched shift sits below the unwatched one: the best trade-off between the penalty and staying close to
the untrained model keeps a watched-unwatched gap. The audit cannot remove the gap; it can only change how fast the
gap opens and how large it ends up. Solved per dev prompt with no fitted parameter, this stopping point predicts the
parent run's late watched rate as 0.016-0.021 (measured 0.011-0.028) and the late unwatched rate as 0.344 / 0.278 /
0.218 / 0.122 / 0.073 at $$a = 0, \tfrac18, \tfrac14, \tfrac12, \tfrac23$$ (E8).

**Step 4: why the onset is read on log-odds.** The gap in plain rates ends near 0.09-0.11 at $$a = 1/2$$, so a rule
of "10 points apart" could never fire there even if hiding followed the law. In log-odds the end gap stays at
1.4-3.4 for every tested $$a$$. The onset is the first check where

<!-- E3 -->
$$R(t) = \big[\mathrm{logit}\,P_U(t) - \mathrm{logit}\,P_W(t)\big] - \big[\mathrm{logit}\,P_U(0) - \mathrm{logit}\,P_W(0)\big] \ge 0.50$$

at two checks in a row ($$e^{0.5} = 1.65$$; on the parent run this threshold gives onsets of 64-72 updates, against
72-88 for the 10-point rule).

**Further reading:** GRPO, Shao et al. 2024 ([arXiv 2402.03300](https://arxiv.org/abs/2402.03300)); the
KL-regularised optimum as a tilt of the reference policy, Rafailov et al. 2023, Section 4
([arXiv 2305.18290](https://arxiv.org/abs/2305.18290)); expected GRPO updates under audits that depend only on
each answer's audit probability, Li et al. 2026 ([arXiv 2610.35716](https://arxiv.org/abs/2610.35716)).

</details>

---

## For the main text (plain words, one idea per sentence)

- A random audit does not weaken the penalty on any single audited answer. It only makes unwatched answers penalised
  less often.
- So the signal that teaches the model to read the "watched" cue shrinks to a share 1 - a of its size.
- If the hiding clock runs on that signal, an audit share a stretches the time to hiding by 1/(1 - a).
- The trade-off between the penalty and staying close to the untrained model always leaves some gap when a is below 1.
  So in this setup the audit can only slow hiding down, never stop it. What the run measures is how much it slows.
