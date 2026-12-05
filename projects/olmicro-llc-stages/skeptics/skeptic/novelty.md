# Novelty check (Vera, skeptic) — olmicro-llc-stages

Claim checked: scoring SGLD-LLC change points of a released language model against an EXTERNAL skill-emergence clock
(benchmark threshold crossings on the model's own checkpoints), with a random-placement null and the loss curve
as a rival under the same hit rule. Searched 2026-12-05 (web search, three queries).

| Work | What it does | Same test? |
|---|---|---|
| Hoogland et al., arXiv 2402.02364 (The Developmental Landscape of In-Context Learning; later title "Loss Landscape Degeneracy and Stagewise Development in Transformers") | SGLD-LLC on a ~3M 2-layer LM and an ICL-regression transformer; stage boundaries = LLC plateaus (slope ~ 0 in log t); stages validated by behavioural/structural probes they design | No: internal stage validation, no external benchmark clock, no loss rival, no null |
| Lau, Furman, Wang, Murfet, arXiv 2308.12108 | the SGLD-LLC estimator; DLN known-answer checks | No: estimator paper |
| Wang et al., arXiv 2410.02984 (refined LLC, attention heads) | per-head refined LLC over training of a 3M LM | No: no benchmark clock |
| Ji, Wang, Sun, arXiv 2611.00640 | Pythia-1B, 154 checkpoints, Fisher-spectrum (quadratic) LLC part per component vs an intervention-found Dyck circuit | No: not SGLD, not benchmark emergence, no random-placement null |
| Timaeus 2025-10-13 (LLC and compressibility) | LLC vs compression resistance across checkpoints | No |
| arXiv 2601.16979 (Language Model Behavioral Phases are Consistent Across Architecture, Training Data, and Scale) | behavioural phases over 1,400 checkpoints, Transformer vs Mamba vs RWKV | No: behaviour only, no LLC; relevant because it reports phases in recurrent models |
| arXiv 2510.24963 (Towards Spectroscopy: Susceptibility Clusters in Language Models) | SGLD susceptibilities on Pythia-14M | No: no stage-vs-benchmark test |
| Schaeffer et al., arXiv 2304.15004 | threshold metrics can manufacture "emergence" | Relevant caveat (threshold rule), not the same test |

Verdict: I found no published test of LLC change points against benchmark skill emergence on a non-transformer
hybrid with a loss rival. The test is new as far as these searches reach. Not checked: workshop papers and
unindexed preprints.
