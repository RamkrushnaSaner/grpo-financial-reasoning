# Known gaps

Open items only, most important first. What was fixed is in the [changelog](../CHANGELOG.md).

## The task limits what the results can show

- **Four synthetic templates.** Held-out questions are new numbers in known sentences. Nothing here measures transfer to other question types or to real documents.
- **The plateau is arithmetic.** Every wrong greedy answer sets up the right calculation ([RESULTS.md](RESULTS.md#why-answers-are-wrong)), so more GRPO on this task mostly rewards better mental arithmetic. A calculator tool or harder multi-step questions would test reasoning.
- **No abstention.** Every training question can be answered, so "cannot determine" always earns the least in its group. On an unanswerable probe question the trained model invented the missing number.
- **One model size, three seeds per configuration.** Differences below about 2 to 6 points of sampled strict accuracy are not resolved, depending on the spread across seeds.

## Method

- **The default reward has a loophole.** `correct_graded` reads the last number when the `Answer:` line is missing. In Run 6 this cost format compliance (61.7% to 20.0%); under the current settings only 1.2% of samples use it. `configs/gated.yaml` closes it. Switch to it if format compliance drops.
- **Every token of an answer gets the same advantage**, so GRPO cannot tell which step of an answer was wrong.
- **No early stopping or checkpoint selection.** The adapter evaluated is always the last one. `evaluation.curve_every` plots held-out progress, but nothing acts on it.

## Measurement

- **Training accuracy is not a learning curve.** Each update uses different questions, so changes over time mix learning with question difficulty. Only the held-out comparison is paired.
- **The ablation configs have not been run with the current method.** Their earlier results (run 4 in RESULTS.md) used other settings and one seed.
- **Sampled answers are scored but their texts are not saved**, so the error analysis covers greedy answers only.
- **A T4 run does not repeat bit for bit.** Two runs of the same code and seed differ by about 4e-6 in the adapter after 10 updates. `tools/same_training.py --real --repeat` measures this next to a change.
- **Raw data of the first five runs was not kept** (RESULTS.md, exploratory runs).

## Scaling

- **Gradient checkpointing is off**, because it conflicts with switching the adapter off for the reference policy, and answers are scored one group at a time. This is fine for 0.5B on a T4; a larger model needs another way to hold the reference.
- **Log-probabilities use the full vocabulary's `log_softmax`.** Gathering the chosen token's logit minus `logsumexp` would save memory, but it changes the rounding and so ends the bit-for-bit match with earlier runs.
