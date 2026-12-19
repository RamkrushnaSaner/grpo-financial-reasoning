# Known gaps and technical debt

What to address before trusting new experiments, in priority order. Each item
says what is wrong, the evidence, and where in the code a fix belongs. Items
marked **fixed** were resolved in v2.0.0 and are listed so the history is clear.

## A. Before the next GPU experiment

(A1, first the untested GPU path and then the choice of weight precision, is fixed: see the table at the end.)

(A2, three seeds unable to resolve the effect of training, is fixed by the
sampled strict accuracy: see the table at the end.)

**A3. The reward has a known loophole.** `correct_graded` parses the last
number when the `Answer:` tag is missing, so correctness can be earned without
the output contract; in Run 6 format compliance fell 61.7% → 20.0%.
`configs/gated.yaml` (`correct_gated`) closes it; inside the contract the two
rewards are identical (`tests/test_rewards.py`). On a T4 (2026-12-18, three seeds
each) it was inconclusive against `base.yaml`: +0.6 pp sampled strict accuracy,
95% CI −3.0 to +4.1, so by the rule fixed in `notebooks/reward_t4.ipynb` it was not
adopted. The loophole itself barely mattered there: 1.2% of samples had a right
number without a readable `Answer:` line (0.1% gated), and format compliance was
100%. *Revisit* if format compliance drops (longer training, a harder task); to
settle the comparison at a 2-point margin would take about 5 seeds a side.

(A4, answers rounded too coarsely, was checked and is not a problem: see the table at the end.)

## B. Method limitations (deliberately unchanged; extension points exist)

(B1, one question per update, is fixed: see the table at the end.)

(B2, dividing by the group's spread, and B3, per-answer length normalisation, are fixed: see the table at the end.)

**B4. Every token gets the same advantage.** Shared arithmetic errors (probe A3)
never discriminate within a group, so GRPO has no signal to fix them.

**B5. LoRA dropout** broke ρ = 1 at μ = 1 (clip fraction 0.0038). **Fixed in
2.1:** every config uses 0 except `run6.yaml`, which reproduces Run 6.

**B6. No abstention.** Every training question is answerable, so "cannot
determine" always gets the lowest reward in its group (probe D1 fabricated a
number). Matters only if the task should include unanswerable questions.

(B7, the k3 KL term's gradient, is fixed: see the table at the end.)

## C. Measurement and engineering

**C1. No early stopping or checkpoint selection**: the adapter evaluated is
always the last one. Held-out progress during training can now be watched
(`evaluation.curve_every`, the progress chart, 2026-12-16), but nothing acts on
it yet.

**C2. Training telemetry is confounded by question difficulty**: one question
per step means window-to-window changes in training accuracy mix learning with
which questions were drawn. Only the held-out comparison is paired. In the
noise floor runs, training `gain` was −0.11 to −0.13 on float32 while held-out
accuracy rose: the last 15 training questions hold 11 percentage questions
against 6 in the first 15. Differences in `gain` between runs are still fair
(the order is shared); its sign within one run is not a learning measure.

**C3. Memory and speed.** Gradient checkpointing is off (it conflicts with
adapter swapping) and sequences are scored one at a time; generation is most of
the wall-clock. Fine for 0.5B on a T4; a larger model needs a different
reference-policy mechanism. Held-out greedy answers are batched
(`evaluation.batch_size: 64` in `base.yaml`; on a T4, identical answers and
8.0 → 0.4 min), and so are the samples since step 1b. Training with
`training.questions_per_step` B > 1 samples the B questions' groups in one call
(B·G rows); scoring them for the update is still one group at a time, which keeps
memory at one group's graph. At μ = 1 without dropout the update reuses its own
forward pass for the "old" log-probabilities instead of a separate one (roadmap
step 5: 15% less time per update on a T4, 32.3 → 27.3 s). Log-probabilities
are taken with `log_softmax` over the full vocabulary, which is numerically stable;
gathering the chosen token's logit and subtracting `logsumexp` would only save the
`[T, vocab]` intermediate, which 0.5B on a T4 does not need, and it changes the
rounding, so it would end the bit-for-bit match with every earlier run. Left as is
on purpose; worth doing for a larger vocabulary or longer answers.

**C4. Fixed (roadmap step 5):** `adapter.pt` is the project's own format, but
`grpo export RUN_DIR` writes the same weights as a standard peft adapter (and with
`--merged` a standalone model) and checks that they reproduce the trained policy;
`tools/check_export.py` reloads them with transformers + peft alone.

**C5. The probe set has 15 questions**: it shows *what* changed, not how much.

**C6. `docs/LEARNING_NOTES.md` predates Run 6** and quotes some superseded
numbers; its provenance note lists them.

**C7. A T4 run does not repeat itself bit for bit.** The same code with the same
seed trained adapters up to 4.4e-6 apart in 10 updates (`polish_t4.ipynb`): the
answers sampled in training were identical, the evaluations after training were
not. GPU kernels that add in a varying order are the likely cause. Differences of
that size between runs with the same seed are noise, and
`tools/same_training.py --real --repeat` measures them next to a change.
`torch.use_deterministic_algorithms(True)` would probably remove them at some speed
cost; not tried.

## Fixed in 2.1 (unreleased)

| issue | fix |
|---|---|
| Rollouts inherited the model's own top-k and repetition penalty (off-policy) | every decoding setting explicit; `sampling.inherit_model_defaults` reproduces the old call |
| Evaluation decoded with training's sampling settings | `evaluation.decoding` |
| LoRA dropout 0.05 broke ρ = 1 | dropout 0 in every config except `run6.yaml` |
| Reference-policy check ran in train mode, where dropout hides a broken reference | runs in eval mode |
| No guard against a NaN/inf loss or gradient | update skipped and counted; run stops after `training.max_nonfinite_steps` |
| No truncation, entropy or all-wrong-group telemetry | logged per step in `metrics.jsonl` and plotted in `curves.png` |
| Model revision, hardware, dtypes and memory not recorded | `model.revision`; `manifest.json` records hardware, the model commit and dtypes loaded, time per stage and peak memory |
| 60 test questions: a real 10-point difference detected 31–58% of the time | `evaluation.n: 200` on `task.size: 650` (questions 0–499 unchanged); pass@k on the first 60 (`evaluation.k_questions`) to bound T4 time |
| 7 of the 60 Run 6 test questions repeat a training question verbatim | `task.dedup_eval` skips held-out questions that repeat a training (or earlier held-out) question |
| Headline accuracy credited answers outside the output contract | strict accuracy (correct and `Answer: <number>`) is the primary metric and the verdict; lenient is reported next to it |
| Several runs each tested at p < 0.05 with no correction | the summary adds Holm-adjusted p-values across the runs in the table |
| No way to measure seed noise | `grpo sweep ... --seeds` and `make noise-floor`: mean, sd and range across seeds; seeds share one baseline via `evaluation.seed` |
| The noise floor had not been measured (A2 before 2026-12-15) | `notebooks/noise_floor_t4.ipynb` on a T4: sd 2.75 pp of strict accuracy across seeds 1–3 of `base.yaml` in float32; what that implies is the new A2 |
| The base-model evaluation cache ignored `model.dtype`: float32, float16 and bfloat16 shared one baseline (found in the 2026-12-15 review; no reported result affected) | `model.dtype` is in `EVAL_KEYS`, left out of the hash at `auto` so older caches stay valid; tested in `test_evaluation.py` and end to end in `test_cli.py`, and a mutation |
| Three seeds could not resolve the differences training produces (A2 until 2026-12-16): on greedy strict accuracy the sd across seeds was 2.75 pp for an effect of +2.7 pp | The sampled strict accuracy (8 samples per question, all 200 questions) is the primary metric: on the noise-floor models it showed training as +23.2 ± 2.0 pp (signal-to-noise 11.7 against 1.0), so three seeds detect about 6 pp (docs/RESULTS.md) |
| Answers rounded to one decimal or a whole number count as wrong under the 0.5% tolerance (A4 until 2026-12-18; 53 of 153 projection questions would fail if rounded) | `grpo.evaluation.coarse_rounding` on the T4 evaluations: none of the base model's 81 wrong greedy answers is the label rounded to one decimal, 4 are whole numbers (growth and comparison), and 0–1 of 200 after training, none for projections. The tolerance costs nothing through rounding; the dataset is unchanged |
| GRPO's objective as published had three biases (B2, B3, B7 until 2026-12-18): dividing by the group's spread gave a near-miss among wrong answers the push of a right answer; per-answer length normalisation pushed long wrong answers less per token; the k3 KL term's gradient is the forward KL's | `algorithm.advantage: group_mean`, `loss_normalisation: constant`, `kl_estimator: k2` (`tests/test_objective.py`), with β rescaled to keep the KL pull's relative strength (`matched_beta`: 0.04 → 0.0123). On a T4, at β 0.04 the corrections were 5.1 pp worse (a 2–3× stronger relative pull); at 0.0123 they matched the published objective (53.2 ± 0.8% against 53.5 ± 0.6%, 95% CI −2.0 to +1.3 pp). `base.yaml` uses them; `published.yaml` and `run6.yaml` keep GRPO as published |
| Each optimizer update used one question's answers (B1 until 2026-12-17), so its direction depended on which question came up | `training.questions_per_step` (`grpo_batch_step`: the mean gradient of B questions; B = 1 is the old step bit for bit). On a T4, B = 8 gave 53.5 ± 0.6% sampled strict accuracy after 60 updates against 46.4 ± 2.0% (Welch p = 0.018, three seeds each, rule fixed in advance) at ~28 s per update against ~8; `base.yaml` uses 8, `run6.yaml` 1 |
| The held-out evaluation answered one question per `generate` call: 13.6 min for the base model on a T4, longer than training | `evaluation.batch_size` (left-padded batches; 64 in `base.yaml`): on a T4 all 200 answers identical to one at a time at every size tried, greedy part 8.0 → 0.4 min, full evaluation 5.7 min (docs/RESULTS.md) |
| The format bonus was paid for the tag alone ("The Answer: is 7 then 8"), from which the strict parser reads no answer | `task.strict_format`: the format reward and metric need an `Answer: <number>` the strict parser reads, so they agree with `correct_gated` and strict accuracy |
| The parser read "Answer: 1,234.50" as 1, and an answer with a Unicode minus ("−5.2") or a minus before the dollar sign ("-$5.2") as positive | thousands separators, U+2212 and similar minus signs, and "-$" are read correctly; `task.legacy_parser` keeps Run 6's parser |
| The weight precision was not chosen; the 4-bit model kept bfloat16 parts a T4 cannot run natively | `grpo precision` on a T4: float32 was the fastest and exact, 4-bit the slowest and matched float32's greedy answer on 1 of 20 questions; `base.yaml` uses float32, pinned to commit 7ae5576 |
| The GPU path had not run since the refactor (A1 before 2.1) | Phase 0 on a T4 reproduced Run 6: every greedy number identical; pass@6 after training differs only because the original evaluation was not reseeded |
| The model commit was not recorded (`config._commit_hash` is unset in transformers 5) | read from the Hugging Face cache folder the weights came from |
| A Colab disconnect restarted the running stage from zero (a training run, a 200-question evaluation) | training checkpoints every `training.checkpoint_every` steps and evaluation progress every `evaluation.save_every` questions, resumed bit-for-bit on CPU; `grpo diagnose` resumes per section; `grpo.notebook.StageRunner` and the phase 0 notebook skip finished stages after a reconnect |
| Fixed answer tolerances (±$0.10, ±0.5 points) credited wrong arithmetic: probe A4's 5.184 for 5.088, and 99% of projections computed with a growth rate one point off | `task.tolerance_mode: relative`: within 0.5% of the label, with a small floor near zero; all exact and two-decimal answers still pass (`tools/tolerance_study.py`) |

## Fixed in v2.0.0

| issue | fix |
|---|---|
| Growth labels inconsistent with their question (63/104 train, 11/60 held-out) | dataset `version: 2`; `version: 1` kept for reproduction |
| Significance computed with the SE of one proportion; no per-question results | per-question records, exact McNemar, paired bootstrap |
| Training cache keyed by run name, not settings | training fingerprint in `train.json` |
| pass@k sampling depended on earlier RNG use | evaluation seeds with `experiment.seed` |
| Stop detection used only the tokenizer EOS id | `Policy.stop_token_ids()` |
| Loss, gradient norm and mean reward not logged | per-step `metrics.jsonl` |
| Domain logic inside the GRPO step | `Task` interface; the step is task-agnostic |
| Reward arms hard-coded | reward components composed in config |
