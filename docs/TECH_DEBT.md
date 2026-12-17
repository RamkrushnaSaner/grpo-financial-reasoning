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
`configs/gated.yaml` (`correct_gated`) closes it but has never been trained.
*Action:* `grpo sweep configs/base.yaml configs/gated.yaml --seeds 1 2 3`,
compared on the sampled strict accuracy: three seeds per config detect a
difference of about 6 pp (sd 2.0 pp across seeds), 4 seeds about 5 pp.

**A4. Projections rounded to one decimal count as wrong.** The relative
tolerance (fixed in 2.1, below) accepts answers within 0.5% of the label, so
$2.5B for $2.53B (1.2% off) fails; this affects 53 of the 153 projection
questions if the model rounds them that way. It is deliberate: at that
precision a correct answer and one computed with the growth rate a point off
can be the same number, and accepting coarser answers would let the policy
raise its reward by being vaguer. *Action:* re-score the base model's answers from
the Phase 0 run (texts in `<output_dir>/_baselines/*.json`) to see how often
it rounds projections to one decimal; if often, make the dataset ask for two
decimals rather than loosen the tolerance.

## B. Method limitations (deliberately unchanged; extension points exist)

(B1, one question per update, is fixed: see the table at the end.)

**B2. Dividing by the group std amplifies tiny differences.** In a group where
every answer is wrong, the format bonus or tiny partial credits become
full-size advantages. `algorithm.advantage: group_mean` (mean-centring only, as in
Dr. GRPO) exists since roadmap step 3. On a T4, `configs/unbiased.yaml` (this
and the B3 and B7 corrections, β = 0.04) was 5.1 pp worse than `base.yaml` (48.4%
± 1.1 against 53.5% ± 0.6, p = 0.005) with 41% less KL, so `base.yaml` keeps
`group_std`. Not yet separated: the corrections themselves, or the KL pull, which
at the same β is relatively 2-3x stronger with mean-centred advantages.
`notebooks/objective_matched_t4.ipynb` separates them: the same corrected runs with
only β changed, to the value with the old relative strength (`matched_beta`).

**B3. Per-answer length normalisation has a known length bias** (long wrong
answers are penalised less per token). `algorithm.loss_normalisation: token`
(DAPO) or `constant` (Dr. GRPO) exist since step 3; in the same comparison wrong
answers became 1.7 tokens shorter (p = 0.03), but the arm was worse overall, so
`base.yaml` keeps `answer`. No length blow-up was observed (mean length fell 57 → 47).

**B4. Every token gets the same advantage.** Shared arithmetic errors (probe A3)
never discriminate within a group, so GRPO has no signal to fix them.

**B5. LoRA dropout** broke ρ = 1 at μ = 1 (clip fraction 0.0038). **Fixed in
2.1:** every config uses 0 except `run6.yaml`, which reproduces Run 6.

**B6. No abstention.** Every training question is answerable, so "cannot
determine" always gets the lowest reward in its group (probe D1 fabricated a
number). Matters only if the task should include unanswerable questions.

**B7. The k3 KL term pulls in the wrong direction.** Differentiating k3 gives the
gradient of the forward KL(ref ‖ π), not of the KL(π ‖ ref) the objective names
(checked exactly in `tests/test_objective.py`). `algorithm.kl_estimator: k2`
follows KL(π ‖ ref) since step 3; `base.yaml` keeps k3, as DeepSeekMath does,
after the same comparison (B2).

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
memory at one group's graph.

**C4. The adapter is a raw tensor file** (`adapter.pt`), loadable by
`Policy.load_adapter` only. Using it elsewhere needs a conversion to a peft
adapter (`save_pretrained`).

**C5. The probe set has 15 questions**: it shows *what* changed, not how much.

**C6. `docs/LEARNING_NOTES.md` predates Run 6** and quotes some superseded
numbers; its provenance note lists them.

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
