# Lessons: bugs, corrections, and falsified claims

Almost every failure in this project was **silent**: training ran, curves moved, and nothing raised. `tools/mutation_test.py` puts most of them back one at a time and checks that the tests notice.

## Silent bugs

| # | bug | why it was silent | fix |
|---|---|---|---|
| 1 | mask started at `plen` | dropped the first generated token from every gradient | `plen-1`; asserted |
| 2 | `[\d.]+` number regex | `float("8.25.0.0")` raised mid-rollout and looked like a hang | `-?\d+(?:\.\d+)?` |
| 3 | NaN reward | `float('nan')` parses, flows through `exp()`, poisons every advantage in the group | `isfinite` guard |
| 4 | prompt/reward contract mismatch | the format reward never fired; the run stalled at 0% format | one-shot worked example |
| 5 | gradient checkpointing + adapter toggling | `CheckpointError`: 404 tensors saved vs 57 recomputed | checkpointing off, score one sequence at a time |
| 6 | partial-credit telemetry at each run's own λ | graded credit is λ·exp(−ρ/κ), so the metric scaled with the hyperparameter; ~93% of a reported "hacking signal" was arithmetic | fixed `telemetry_lam` |
| 7 | endpoint trend estimator | single steps average only G=6 samples: ~4× noisier than a window | `window_mean` |
| 8 | cache restored metrics but not weights | the "GRPO" model was silently the base model; the A/B showed no difference | `train_run` restores weights or retrains |
| 9 | reused a single-use context manager | peft's `disable_adapter()` is a generator; re-entry raised `AttributeError` | re-enterable `Policy.use_base()` |
| 10 | no test that reference ≠ policy | a no-op reference gives KL ≡ 0; the leash silently does nothing | `grpo run` checks it after training |
| 11 | parser fallback in the reward path | correctness fired without the output contract; format 61.7% → 20.0% | strict accuracy became the measure; `correct_gated` closes the loophole (inconclusive on accuracy, `configs/gated.yaml`) |
| 12 | LoRA dropout at μ=1 | `logp_old` in eval mode, `logp_new` in train mode, so ρ ≠ 1 | `lora_dropout: 0.0`; `max \|ρ−1\|` logged |
| 13 | `get_logger` returned early if any handler existed | a second run in the same session never wrote its log file | one run = one log file |
| 14 | subgroup rows used the overall n for their standard error | 1-step significance reported as 5.4 SE instead of 3.3 SE | per-row n |
| 15 | growth labels computed from the exact rate, question shows a rounded revenue | training and evaluation ran normally; 11 of the 60 held-out labels are more than 0.5 points from what their question gives | dataset `version: 2` (v1 kept for reproduction) |
| 16 | before/after "z" divided a difference by the SE of one proportion, and per-question outcomes were not saved | the overall verdict happened to survive; subgroup claims did not | per-question records + exact McNemar test |
| 17 | training cache keyed by run name only | a changed config with the same name silently reused the old adapter | training fingerprint stored in `train.json` |
| 18 | pass@k sampling not seeded at the start of an evaluation | BEFORE and AFTER sampled numbers depended on how much randomness earlier (or cached) stages had used | `evaluate` seeds at the start (`evaluation.seed` since 2.1) |
| 19 | stop detection used only the tokenizer's EOS id | an answer ending on a second stop token (which may equal the pad id) would be scored into its padding; not observed in Run 6, found by review | `Policy.stop_token_ids()` merges tokenizer and generation config |
| 20 | rollouts and evaluation inherited the model's own sampling defaults | `generate` was called with temperature and top-p only; Hugging Face filled in the rest from Qwen2.5-Instruct's `generation_config` (top-k and a repetition penalty), so training sampled from a filtered distribution the loss never sees (off-policy) and "greedy" evaluation carried a repetition penalty. Nothing failed; the numbers simply came from a different procedure than the one documented | every decoding setting passed explicitly (`sampling`, `evaluation.decoding`); `inherit_model_defaults` reproduces the old calls |
| 21 | the reference-policy check (test 7) ran in train mode | it runs right after training; with LoRA dropout, two passes of the same weights differ at random, so a reference that silently returned the policy would still look different and pass | eval mode inside the check |
| 22 | 7 of the 60 held-out questions in Run 6 repeated a training question word for word | questions are held out by index, and random draws from four small templates repeat; a repeat looks like any other test question, but answering it can be memory rather than skill | `task.dedup_eval` skips held-out questions whose text repeats a training question |
| 23 | the answer tolerance credited wrong arithmetic | a fixed ±$0.10 is 4% of a $2.5B answer but 0.7% of a $15B one; every test passed because the labels themselves were within tolerance, and a credited slip looks exactly like a correct answer in the accuracy number | `task.tolerance_mode: relative` (0.5% of the label); `tools/tolerance_study.py` measures both rules |

Bugs 13 and 14 were found while building the first repository; 15–19 during the v2.0.0 refactor; 20–23 in the post-release audit.

## Claims falsified by the project's own experiments

1. **"The format reward is inert once high."** The affine-invariance theorem is true, but its precondition (saturation) was not met: format variance exceeded correctness variance at 60 steps.
2. **"Removing format is a clean ablation arm."** It was the only arm whose exact correctness did not improve.
3. **Three detector architectures for reward hacking.** v1 watched trends and missed a level shift; v2 compared learning to zero instead of to the control; v3 scored 3/3 only because of contaminated telemetry (bug 6).
4. **"Truncation at 112 tokens caused the baseline to drop from 27.5% to 16.7%."** Runs 4 and 6 measured identical baselines at 112 and 160 tokens. The cause was eval-set composition.
5. **"λ = 0.6 cost 7.5 pp at 1.2 SE."** With the correct n=40, it is 0.95 SE: suggestive, not significant.
6. **"GRPO narrows the pass@1↔pass@G gap."** In run 6 it widened by 1.4 pp. Inside the noise, but the prediction was not confirmed.
7. **"A4 shows the trained model answering correctly."** It chose the right formula (one year, not ten) but computed 4.8 × 1.06 = 5.184 instead of 5.088; the ±$0.10 tolerance around the label 5.09 scored it correct.
8. **"+26.7 pp at 4.1 SE; 1-step at 3.3 SE."** The SE was that of a single proportion. The reproduction supplied the paired test: lenient accuracy p = 0.00003, the 1-step and 2-step gains p = 0.008 each. It also showed that none of it was strict accuracy (10.0% before and after).
9. **"60 steps barely move the float32 policy (KL 0.02–0.03)."** That KL is per token, about 1.2 nats over a 47-token answer. Re-scored with 8 samples per question, the same three runs doubled the share of the policy's own answers that are strictly correct (23.2% → 46.4%, +23.2 ± 2.0 pp) while greedy accuracy moved +2.7 ± 2.8 pp. Greedy decoding reads only the most likely answer, which was already right where the model could be right; GRPO had made the right answers far more probable.
10. **"Eight questions per update lift greedy accuracy by 10 points."** That was seed 1 (56.5% → 66.5%, the highest greedy score so far). Seeds 2 and 3 gained 5.5 and 6.0 points, and against one question per update the greedy difference is +4.5 pp (95% CI −1.5 to +10.5, p = 0.10): not shown. The sampled strict gain held (seed 1: 53.2%; three seeds: 53.5% ± 0.6). One seed's best metric is where its luck shows most.
11. **"Removing the published objective's known biases costs nothing."** On a T4 the three corrections together (mean-centred advantages, every token weighted alike, the KL gradient the objective names) were 5.1 points worse (48.4% ± 1.1 against 53.5% ± 0.6, p = 0.005) at the same β = 0.04. The risk was named before the run: β is weighed against the advantages, and mean-centred advantages are two to three times smaller than unit-spread ones, so the same number pulls harder (the KL fell 41%). It was that: with β rescaled to keep the pull's relative strength (0.04 → 0.0123), the same corrections matched the published objective (53.2% ± 0.8; 95% CI −2.0 to +1.3 pp) and gained 4.8 points over β = 0.04.

## Principles that came out of this

- **Measure against a control, not against zero.** Reward hacking at λ = 0.6 looked like a healthy run in isolation.
- **The measurement stick must never move with the optimisation target.** Score every arm with the same metric at the same fixed parameters.
- **Level, trend, and relative-to-control are different questions.** Every failed detector answered the wrong one.
- **Read the completions.** Metrics said "all clear" several times while four paragraphs of model output showed the problem.
- **Mutation-test the tests.** Three of twelve reintroduced bugs initially passed the suite.
- **Quote the error bar with the number, for the right n, and pair what is paired.**
- **Check that every label can be derived from its own question.** A generator bug is invisible to every metric that trusts the labels.
- **A coefficient keeps its number, not its meaning, when what it is weighed against changes scale.** Compare at matched strength, or say that the comparison is not.
- **A design sized for one spread can be inconclusive at another.** Three seeds a side settled the batch size and the objective but not the gated reward, whose runs spread twice as much (sd 1.7 points against 0.8): say so, rather than adding seeds until the answer suits.
- **Read the texts before trusting the table that sorts them.** The first error classifier passed its tests and still misread 74 of the 311 wrong answers (24%): its slip threshold was looser than the answer tolerance, it skipped "≈", and it preferred a coincidental formula match over a slip the text showed. Only reading the answers found that. The corrected table says something different: every wrong answer is arithmetic.
- **Run the old code twice before calling a GPU difference real.** On the T4 the same code and seed trained adapters 4.4e-6 apart; without that second run, the 6.4e-6 between new and old code would have looked like a change in training, when the logs (ρ exactly 1 in 360 updates) show it cannot be.
- **Fix the decision rule before the run, and count the cost both ways.** Eight questions per update were adopted by a Welch test chosen in advance, and were judged per update; per minute of training, one question per update run longer did nearly as well on one seed.
