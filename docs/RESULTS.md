# Results

All experiments use Qwen2.5-0.5B-Instruct and synthetic one- and two-step financial questions, and ran on a Colab T4. The summary file of every experiment from Run 6 on is in [`data/`](data/), and `tests/test_results.py` recomputes the headline figures below from those files.

**Metrics.** *Strict* accuracy counts an answer only when the number is right and written as `Answer: <number>`.

- **Sampled strict accuracy** (primary): the share of the model's own samples (8 per question, temperature 1) that are strictly correct, averaged over the questions.
- **Greedy strict accuracy**: the same check on the single most likely answer.

"± x" is the standard deviation across training seeds. Comparisons between configurations use Welch's t-test on three seeds per side, with the decision rule fixed before the run.

## Current method

`configs/base.yaml`, 60 updates of 8 questions, seeds 1–3, 200 held-out questions:

| metric | untrained | after GRPO (seeds 1 / 2 / 3) | mean | change |
|---|---|---|---|---|
| **Sampled strict accuracy** | 23.2% | 53.4 / 53.9 / 52.3% | **53.2 ± 0.8%** | **+30.0 pp** (95% CI +28.0 to +32.0) |
| Greedy strict accuracy | 56.5% | 61.0 / 65.5 / 61.5% | 62.7 ± 2.5% | +6.2 pp (95% CI +0.0 to +12.3) |
| Format compliance (greedy) | 97.0% | 100 / 100 / 100% | 100% | +3.0 pp |

- **Training mostly made the model consistent.** Its samples are right more than twice as often; its best guess improved much less. The greedy gain is significant on its own in one seed of three (McNemar p = 0.16, 0.004, 0.08).
- **The remaining errors are arithmetic.** Every wrong greedy answer sets up the right calculation and computes it wrong ([below](#why-answers-are-wrong)).
- **Cost:** about 27 s per update, 27 minutes of training per run.

**Limits.** Four synthetic question templates, held out by question and not by template, so this does not measure general reasoning. One 0.5B model. Three seeds per configuration.

## Experiments

| # | experiment | date (2026) | outcome | notebook | data |
|---|---|---|---|---|---|
| 1 | [Run 6 and its reproduction](#1-run-6-and-its-reproduction) | 12-14 | reproduced; the gain was in lenient scoring only | `phase0_t4_diagnostics` | `phase0.json` |
| 2 | [Weight precision](#2-weight-precision) | 12-14 | float32 is fastest and exact | `precision_t4` | `precision.json` |
| 3 | [Noise floor](#3-noise-floor) | 12-15 | greedy accuracy cannot resolve training | `noise_floor_t4` | `noise_floor.json`, `noise_floor_4bit.json` |
| 4 | [Batched evaluation](#4-batched-evaluation) | 12-16 | identical answers, 19× faster | `batched_eval_t4` | `batched_eval.json` |
| 5 | [Sampled strict accuracy](#5-sampled-strict-accuracy) | 12-16 | adopted as the primary metric | `sampled_eval_t4` | `sampled_eval.json` |
| 6 | [Learning curve](#6-learning-curve) | 12-16 | the gain comes in the first 60 updates | `learning_curve_t4` | `learning_curve.json` |
| 7 | [Eight questions per update](#7-eight-questions-per-update) | 12-17 | **adopted**: +7.1 pp, p = 0.018 | `batched_training_t4`, `batched_seeds_t4` | `batched_training.json`, `batched_seeds.json` |
| 8 | [Corrected objective](#8-corrected-objective) | 12-18 | **adopted** at a matched β: no worse | `objective_t4`, `objective_matched_t4` | `objective.json`, `objective_matched.json` |
| 9 | [Gated reward](#9-gated-reward) | 12-18 | inconclusive, not adopted | `reward_t4` | `reward.json` |
| 10 | [Update speed and export](#10-update-speed-and-export) | 12-19 | exact, about 15% less time; export reproduces the model | `polish_t4` | `polish.json` |
| 11 | [Why answers are wrong](#why-answers-are-wrong) | 12-19 | all arithmetic | `errors_cpu` | `errors.json` |

The notebooks are in [`notebooks/experiments/`](../notebooks/experiments/). Experiments 3–6 trained with one question per update, and 3–7 with GRPO's objective as published. Experiments 5–9 share one evaluation of the untrained model.

### 1. Run 6 and its reproduction

Run 6 is the project's first reported run (`notebooks/archive/grpo_master.ipynb`): 4-bit weights, one question per update, 60 steps, one seed, 60 held-out questions, dataset version 1. `configs/run6.yaml` keeps its settings, and on a T4 the rebuilt pipeline reproduced every greedy number exactly. The original run saved no per-question results; the paired tests are from the reproduction.

| metric (greedy unless noted) | before | after | change | better / worse | exact McNemar p |
|---|---|---|---|---|---|
| **Strict accuracy** | 10.0% | 10.0% | 0 | 3 / 3 | 1 |
| Lenient accuracy | 16.7% | 43.3% | +26.7 pp | 16 / 0 | 0.00003 |
| – 1-step questions (n = 23) | 21.7% | 56.5% | +34.8 pp | 8 / 0 | 0.008 |
| – 2-step questions (n = 37) | 13.5% | 35.1% | +21.6 pp | 8 / 0 | 0.008 |
| Format compliance | 61.7% | 20.0% | −41.7 pp | 3 / 28 | 0.000005 |
| pass@1 (sampled, lenient) | 15.8% | 24.4% | +8.6 pp | | |

(pass@6 after training was 58.3% in the original and 68.3% in the reproduction: the original did not reseed before that evaluation.)

- **The gain was entirely in lenient scoring.** The parser fell back to the last number in the text, so the model could earn the correctness reward without the required `Answer:` line, and it stopped writing the line. This is why strict accuracy became the measure.
- **The untrained model was handicapped.** Evaluation inherited a repetition penalty of 1.1 from the model's defaults: strict accuracy was 10.0% with it and 26.7% without, on the first 30 questions. The 4-bit weights cost more still (experiments 2 and 3).
- **Training sampled off-policy.** The inherited sampling filters removed 3.6% of the policy's probability per token on average, which the loss does not account for.
- **The labels had a bug.** 11 of the 60 held-out labels (all growth questions) are more than the allowed 0.5 points away from what the rounded numbers shown give. Both models faced the same labels, so the change is fair and the absolute accuracies are understated. Dataset version 2 fixes them.

`base.yaml` fixes the last three and is judged on strict accuracy. Its reward still has the parser fallback, which is hardly used under the current settings (experiment 9).

On 15 hand-written probe questions Run 6 went from 4 to 8 of 12 scored answers right, with format down from 60% to 27%. That shows what changed, not how much.

### 2. Weight precision

The untrained model stored four ways, each doing the same work (20 greedy questions, fixed reference answers):

| precision | s per group of 6 | s per update | peak GB | mean abs. Δ log p vs float32 | same greedy answer | strict |
|---|---|---|---|---|---|---|
| **float32** | **9.2** | **2.0** | 7.1 | 0 | 20/20 | 55% |
| float16 | 10.9 | 2.2 | 5.4 | 0.0016 | 17/20 | 60% |
| bfloat16 | 12.6 | 3.0 | 6.1 | 0.013 | 16/20 | 60% |
| 4-bit | 18.4 | 3.4 | 5.6 | 0.19 | 1/20 | 30% |

float32 is the fastest on a T4 for a model this small, and it is the model exactly. 4-bit changed 19 of 20 answers. `base.yaml` uses float32.

### 3. Noise floor

Three training seeds with everything else fixed, greedy strict accuracy on 200 questions:

| model | before | after (seeds 1 / 2 / 3) | change |
|---|---|---|---|
| float32 | 56.5% | 61.0 / 60.5 / 56.0% | +2.7 ± 2.8 pp, significant in no seed |
| 4-bit | 28.5% | 37.0 / 45.5 / 47.5% | +14.8 ± 5.6 pp, significant in all three |

- The untrained float32 model beats every trained 4-bit model: much of what training gained on the 4-bit model was compensating for quantisation.
- On greedy accuracy, three seeds per side detect a difference of about 8.5 pp (80% power), far more than training produced. Experiment 5 replaced the metric.

### 4. Batched evaluation

The 200 questions answered greedily in left-padded batches, against one question per call:

| batch size | 1 | 8 | 16 | 32 | **64** |
|---|---|---|---|---|---|
| minutes | 7.96 | 1.54 | 0.92 | 0.56 | **0.42** |
| identical answers | – | 200/200 | 200/200 | 200/200 | 200/200 |

The full evaluation of the time (with sampling on 60 questions) went from 13.6 to 5.7 minutes. `base.yaml` uses 64.

### 5. Sampled strict accuracy

The untrained model and the three float32 models of experiment 3, re-scored with 8 samples per question:

| score | before | after (seeds 1 / 2 / 3) | change | change ÷ sd across seeds |
|---|---|---|---|---|
| greedy strict | 56.5% | 61.0 / 60.5 / 56.0% | +2.7 ± 2.8 pp | 1.0 |
| **sampled strict** | 23.2% | 48.1 / 46.9 / 44.3% | **+23.2 ± 2.0 pp** | **11.7** |

GRPO raises the probability of answers that earn reward. Greedy decoding reads only the most likely answer, so it misses most of that; sampling measures it. The sampled score became the primary metric. At this spread, three seeds per side detect about 6 pp.

### 6. Learning curve

120 updates of one question (seed 1), with a held-out mini-test every 10 (64 questions, 4 samples each):

| update | 0 | 10 | 20 | 30 | 40 | 50 | **60** | 70 | 80 | 90 | 100 | 110 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sampled strict (%) | 19.1 | 29.7 | 37.5 | 40.2 | 41.0 | 44.9 | **49.6** | 46.9 | 46.9 | 46.5 | 45.3 | 46.9 | 47.3 |

The score rose 30.5 points by update 60 and was flat after it. On the full evaluation, 120 updates reached 52.1% against 48.1% for the same seed after 60. `base.yaml` keeps 60.

### 7. Eight questions per update

Each update averages the gradients of 8 questions instead of using one. Rule: adopt if the sampled strict accuracy is higher with two-sided p < 0.05.

| seeds 1 / 2 / 3 | sampled strict | greedy strict | s per update |
|---|---|---|---|
| 1 question per update | 48.1 / 46.9 / 44.3% (46.4 ± 2.0) | 61.0 / 60.5 / 56.0% (59.2 ± 2.8) | about 8 |
| **8 questions per update** | 53.2 / 53.2 / 54.2% (**53.5 ± 0.6**) | 66.5 / 62.0 / 62.5% (63.7 ± 2.5) | 27–29 |

- **Adopted:** +7.1 pp (95% CI +2.6 to +11.6), p = 0.018.
- Greedy: +4.5 pp (95% CI −1.5 to +10.5), p = 0.10, not shown.
- The gain is per update, not per minute: one question per update for 120 updates reached 52.1% in 13.7 minutes (one seed), against 27 minutes here.

### 8. Corrected objective

GRPO's published loss has three known biases: it divides advantages by the group's spread, it averages within each answer, and its KL term follows the forward KL's gradient ([METHOD.md](METHOD.md#three-biases-of-the-published-objective)). `base.yaml` removes all three. Rule: adopt if the lower end of the 95% interval for the difference is above −2 pp.

| seeds 1 / 2 / 3 | β | sampled strict | greedy strict | KL per token, last update |
|---|---|---|---|---|
| published (`published.yaml`) | 0.04 | 53.2 / 53.2 / 54.2% (53.5 ± 0.6) | 63.7 ± 2.5% | 0.052 |
| corrected (`unbiased.yaml`) | 0.04 | 49.6 / 47.8 / 47.8% (48.4 ± 1.1) | 61.2 ± 0.6% | 0.031 |
| **corrected (`base.yaml`)** | 0.0123 | 53.4 / 53.9 / 52.3% (**53.2 ± 0.8**) | 62.7 ± 2.5% | 0.060 |

- **At the same β it was worse:** −5.1 pp (95% CI −7.4 to −2.9), p = 0.005. Without the division by the spread the advantages are smaller, so the same β pulls relatively harder towards the reference.
- **At the matched β it was adopted, by a narrow margin:** −0.3 pp (95% CI −1.97 to +1.31), p = 0.59. It is shown to be no more than 2 pp worse, not to be better.
- β = 0.0123 was computed before the run, from the published-objective runs' logs: 0.04 × their mean reward spread of 0.308 (`grpo.algorithm.advantages.matched_beta`).

### 9. Gated reward

`gated.yaml` pays for correctness only inside the `Answer: <number>` contract, which closes Run 6's loophole. Same rule as experiment 8.

| seeds 1 / 2 / 3 | sampled strict | greedy strict | right number without a readable `Answer:` line |
|---|---|---|---|
| graded (`base.yaml`) | 53.4 / 53.9 / 52.3% (53.2 ± 0.8) | 62.7 ± 2.5% | 1.2% of samples |
| gated | 55.1 / 54.3 / 51.9% (53.8 ± 1.7) | 61.8 ± 2.3% | 0.1% of samples |

**Inconclusive, not adopted:** +0.6 pp (95% CI −3.0 to +4.1), p = 0.64. The loophole barely mattered under the corrected settings: format compliance was 100% in all six runs. Of the untrained model's 81 wrong answers with a readable number, none was the label rounded to one decimal and 4 were rounded to a whole number, so the 0.5% tolerance is not costing accuracy through rounding.

### 10. Update speed and export

- **One forward pass fewer per update.** With one update per batch and no dropout, the "old" log-probabilities equal the update's own, so the separate pass was removed. The ratio they form was exactly 1 in all 360 updates of six earlier runs. Ten updates took 27.3 s each, against 32.1 and 32.6 s in two runs of the old code (about 15% less).
- **A T4 does not repeat itself bit for bit.** The old code run twice with one seed gave adapters up to 4.4e-6 apart; new against old differed by 6.4e-6, the same order.
- **`grpo export` reproduces the model.** Reloaded with transformers and peft alone, the adapter (44.5 MB with its tokenizer) and the merged model both gave the trained model's answers to 8 of 8 questions. Logits differed by 0 for the adapter and at most 2.4e-4 for the merged model.

## Why answers are wrong

`grpo errors` on the greedy answers of the three `base.yaml` runs and of the untrained model:

| | after GRPO, three runs | untrained |
|---|---|---|
| greedy answers right | 376 of 600 (62.7%) | 113 of 200 (56.5%) |
| wrong | 224 | 87 |
| – a written calculation with a wrong result | 222 | 81 |
| – near miss (0.41% and 0.50% off) | 2 | 0 |
| – no `Answer:` line | 0 | 6 |
| – a wrong formula, sign or scale | 0 | 0 |
| **its own first calculation, evaluated exactly, is right** | **224 of 224** | **87 of 87** |

- **The setup is always right and the arithmetic is wrong.** Typical errors: "0.7 / 2.6 = 0.2723" (true 0.2692), "4.8 × 1.06 = 5.008" (true 5.088), and "4.3 + 1.9 + 1.9 = 7.1", where 24 of the 25 wrong sums are off by exactly 1.0. A calculator applied to the model's own setup would make every one of these numbers right.
- **Wrong by question type, after GRPO:** sums 25 of 156, growth 57 of 147, margin 67 of 141, projection 75 of 156.
- **Training trades errors.** Each run fixed 18–27 of the untrained model's 87 wrong answers and broke 8–12 of its 113 right ones.
- **These questions give GRPO little to reinforce.** For 39% of the wrong greedy answers none of the 8 samples was right, and for another 22% only one was. That fits the plateau; it does not prove the cause.

Limits: greedy answers only (sampled texts are not saved), and the setup check takes the first calculation an answer writes.

## Exploratory runs 1–5

These came before Run 6. Only their printed notebook output was seen, no per-question data was saved, and evaluation settings differ between runs. They are history, not evidence.

| run | what | held-out accuracy (lenient) | what it taught |
|---|---|---|---|
| 1 | 600K-parameter character-level model, 300 steps | 0% → 0% | nothing correct was ever sampled, so there was nothing to reinforce |
| 2 | Qwen, plain prompt, 100 steps, n = 40 | 7.5% → 7.5% | format was never followed and most groups had no learning signal |
| 3 | Qwen, one-shot prompt, 100 steps, n = 40 | 27.5% → 52.5% | one worked example fixed the format (50% → 100%) |
| 4 | reward ablation, 60 steps per arm, n = 60 | 16.7% → binary 35.0%, graded 43.3%, graded without format 33.3% | graded rewards removed groups without a signal (3.3% → 0%); the accuracy differences are not established (one seed) |
| 5 | deliberate failures, 60 steps, n = 40 | control 42.5%, λ = 0.6 35.0%, β = 0 40.0% | without the KL term the KL doubled (0.029 → 0.062); the accuracy differences are not established |
