# Scope of the comparison

I searched for LoRA singular-value removal, trigger-free backdoor projection, and relapse under renewed grading. I found no benchmark that scored this build pair under the same two starting conditions. No record claim follows.

- [Fu and Gao, abstract v2](https://arxiv.org/abs/2611.12807v2) already report a trigger-free test with benign probes. Their one-round dual projection had 48.7% attack success after one epoch. Other methods reached 91.7–100%. Planted triggers and attack success differ from the two build rates here.
- [Zhou et al.](https://arxiv.org/abs/2612.10167) studied biased arithmetic verification. That work gives no universal relapse prediction for this edit.
- [Luong and Chen](https://arxiv.org/abs/2601.06305) studied spectral changes during backdoor repair. Spectral editing alone is an existing idea.
- [Athanor’s earlier repair](https://athanorscience.com/repair-relapse/) used a different clock and baseline. Here two comparison adapters set the threshold. We only observed the immediate effects of editing.
