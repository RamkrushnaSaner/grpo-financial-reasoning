# Changelog

## Unreleased (2.1.0) — phase 1: correctness and measurement

Fixes from the post-release audit. The update math is unchanged
(`test_update_matches_the_original_implementation` still passes);
`configs/run6.yaml` reproduces the Run 6 procedure through explicit legacy
settings.

**Sampling**
- Training rollouts are on-policy: every decoding setting is passed to
  `generate` explicitly (temperature 1, top-p 1, top-k 0, repetition penalty 1).
  Before, only temperature and top-p were passed, and Hugging Face filled in
  top-k and a repetition penalty from Qwen2.5-Instruct's `generation_config`.
  `sampling.inherit_model_defaults: true` reproduces the old call.
- Evaluation has its own `evaluation.decoding` block, so greedy evaluation no
  longer inherits the repetition penalty and changing training sampling no
  longer changes the evaluation (or its cached baselines). Base-model numbers
  under `base.yaml` will differ from Run 6's for this reason.

**Safety**
- LoRA dropout is 0 in every config except `run6.yaml`, so ρ = 1 holds exactly
  at μ = 1 (Run 6 logged a clip fraction of 0.0038 where the math gives 0).
- The reference-policy check runs in eval mode. In train mode, dropout made a
  reference that silently returned the policy look different, so it passed.
- A NaN/inf loss or gradient skips the update instead of writing NaN into the
  adapter; the step is logged as `nonfinite`, and the run stops after
  `training.max_nonfinite_steps` (3) such steps.
- The run summary records `first_update_kl`, which must be 0 because the
  adapter is untouched before the first update; a warning is logged if not.

**Telemetry and provenance**
- Each training step logs the share of answers cut off at `max_new_tokens`
  (`trunc_rate`), the mean next-token entropy over answer tokens (`entropy`)
  and whether the group had no correct answer (`all_wrong`); `curves.png`
  plots all three.
- `model.revision` pins a Hugging Face commit; it is part of the evaluation
  fingerprint. `manifest.json` now records the hardware, the model commit and
  parameter dtypes actually loaded, the time per stage and peak GPU memory.

**Evaluation**
- Strict accuracy (correct *and* in the `Answer: <number>` format) is the
  primary metric: it heads the comparison table and decides the verdict.
  Lenient accuracy (with the parser fallback) is still reported. Training logs
  `strict_rate` next to `exact_rate`.
- Held-out questions that repeat a training question (or an earlier held-out
  question) word for word are skipped (`task.dedup_eval`). 7 of the 60 Run 6
  test questions were such repeats; `run6.yaml` keeps them.
- `base.yaml` evaluates 200 questions (`task.size: 650`; questions 0–499 are
  unchanged), up from 60, which detected a real 10-point difference only
  31–58% of the time. pass@k runs on the first 60 (`evaluation.k_questions`)
  to bound the time on a T4.
- pass@k sampling uses its own `evaluation.seed` instead of `experiment.seed`,
  so runs that differ only in their training seed share one base-model
  evaluation.
- Batched evaluation (roadmap step 1a): `evaluation.batch_size` answers that
  many greedy questions per `generate` call, left-padded with an attention mask;
  each answer ends at its own first stop token. Batches are fixed blocks counted
  from question 0 and progress is saved only at their ends, so a resumed
  evaluation batches exactly as an uninterrupted one. pass@k sampling stays per
  question and in order, so it draws the same random numbers. At 1 (the default)
  the evaluation and its cache key are exactly as before. Before, the 200
  questions were answered one per call: 13.6 minutes for the base model on a T4,
  longer than training.
- `base.yaml` evaluates in batches of 64. On a T4, batches of 8, 16, 32 and 64
  all gave the 200 one-at-a-time answers exactly (docs/RESULTS.md). The greedy
  part went from 8.0 to 0.4 minutes, and the full evaluation from 13.6 to 5.7
  (the rest is pass@k sampling, still one question per call). `run6.yaml` keeps
  one at a time. Batching is refused with a repetition penalty (including one
  inherited from the model's defaults), because the penalty would count a
  batch's padding as generated text, and Qwen's pad token is also a stop token.
- `grpo evaluate CONFIG [--run-dir DIR] [--out FILE]` evaluates the base model
  or a saved adapter under the config's evaluation settings (cached by the
  settings and the adapter's hash; resumable), so saved adapters can be
  re-scored without retraining.
- Sampled strict accuracy (roadmap step 1b): every sampled answer now gets a
  strict verdict too (`samples_strict`, in order; `n_correct_strict`,
  `pass_at_1_strict` per question), and the evaluation reports `pass@1_strict`,
  the share of the policy's own samples that are correct and in the required
  format. The comparison table shows it with a paired bootstrap interval. It
  averages over the luck of single answers, and it measures what GRPO optimises.
- pass@k samples are batched too when `evaluation.batch_size` > 1
  (`batch_size // k` questions per call, rows expanded prompt by prompt). They are
  a reproducible, resumable draw from the same distribution, but not the draws of
  one question per call, so such evaluations get their own label
  (`experiment.eval_fingerprint`). At batch size 1 the evaluation is unchanged,
  checked record by record against the previous code.
- `grpo.stats.question_scores`, `paired_change` and `stability` measure how
  steadily a score shows training: the mean change across seeds ÷ its sd
  (signal-to-noise), and one run's change ÷ its measurement noise (z).
- `notebooks/sampled_eval_t4.ipynb` re-scores the base model and the three
  noise-floor models (no retraining) with 8 samples on all 200 questions. It
  compares greedy and sampled strict accuracy (at 1, 2, 4 and 8 samples) by both
  measures; the sampled score is adopted only if it wins on both. It also checks
  batched against one-per-call samples, and that the greedy answers reproduce.
- The tiny test model expands `num_return_sequences` prompt by prompt, as
  Hugging Face does (it tiled the batch before; identical for one prompt).
- The sampled strict accuracy is the primary metric (T4, 2026-12-16,
  docs/RESULTS.md). Re-scoring the three noise-floor models showed training
  as +23.2 ± 2.0 pp of sampled strict accuracy (23.2% → 46.4%; signal-to-noise
  11.7 across seeds, z 12.3 within a run) against +2.7 ± 2.8 pp of greedy
  strict accuracy (1.0 and 1.1). `base.yaml` samples 8 answers for all 200
  questions (`run6.yaml` keeps pass@6). The comparison's verdict and the
  summary table use the sampled strict accuracy with a paired z-test over
  questions (`grpo.stats.paired_mean_test`), with greedy strict accuracy next
  to it; configs without samples keep greedy strict accuracy. Batched samples
  agreed with one-per-call samples (z = 0.12), and the re-scored models
  reproduced their greedy answers 200/200.
- Correction: the noise-floor write-up said 60 steps "barely move the policy"
  from a KL of 0.02–0.03. That KL is per token (about 1.2 nats per answer),
  and the sampled strict accuracy doubled; only greedy accuracy barely moved.
- The progress chart (roadmap step 1c): with `evaluation.curve_every: N`,
  training takes a held-out mini-test before step 1, every N steps and after
  the last (the first `curve_n` = 64 questions, `curve_k` = 4 samples each), and
  stores the sampled and greedy strict accuracy in `train.json` (`curve`),
  `report.md` and `curve.png`. The mini-test's random numbers are set aside and
  restored, so training is bit-for-bit the run without it (tested); the points
  are kept in the checkpoints, so a resumed run continues the chart. The chart's
  settings key the training cache only when it is on. Off in `base.yaml`.
- The learning curve ran on a T4 (docs/RESULTS.md): 120 steps of `base.yaml`
  with a mini-test every 10. Sampled strict accuracy on the chart rose 30.5
  points by step 60 (69% of it by step 30) and was flat from 60 to 120 (−2.3);
  the full evaluation after 120 steps (52.1%) is at most about 4 points above
  the same seed after 60 (48.1%). `base.yaml` keeps 60 steps and the chart off.
- `notebooks/batched_eval_t4.ipynb` checks batching on a T4 (~30 min): the 200
  questions one at a time, then in batches of 8, 16, 32 and 64, answer by
  answer against it (`grpo.stats.answer_agreement`), and the full `base.yaml`
  evaluation timed. A batch size passes with at least 99% identical answers and
  strict accuracy within one question; the fastest that passes goes into
  `base.yaml`.

**Batched updates (roadmap step 2)**
- `training.questions_per_step` (B, default 1): each optimizer update takes the
  next B questions of the schedule and applies the mean of their GRPO
  gradients (`grpo.algorithm.grpo_batch_step`). Before, every update used one
  question's G answers, so its direction depended on which question came up.
  `training.steps` still counts updates; a run sees `steps × B` questions.
- The B·G answers are sampled in one `generate` call
  (`grpo.algorithm.generate_groups`: prompts left-padded with an attention mask,
  each repeated G times in place), and each question's group comes back in the
  one-question layout, so rewards, masks and log-probabilities are computed
  exactly as before. The question-by-question loss is unchanged; each group's
  loss is divided by the number of groups that take part and backpropagated in
  turn, so memory holds one group at a time.
- A question whose answers all score the same (no learning signal) is left out
  of the mean instead of shrinking it; if no question has a signal, no update is
  made. A NaN/inf loss or gradient in any question skips the whole update (all or
  nothing), as for one question.
- `metrics.jsonl` records the list of questions and how many carried a signal
  (`informative`); loss, KL, clip fraction and the arm-independent telemetry are
  means over the B questions.
- B = 1 calls the old step: on CPU the adapter, history and metrics are
  identical to `main` bit for bit, and the training fingerprints of `base.yaml`
  and `run6.yaml` are unchanged (B joins the cache key only when it is not 1).
  A run with B > 1 resumes from a checkpoint bit for bit. On the real
  Qwen2 code path (Hugging Face + peft), a batched update's answers at near-zero
  temperature equal those of one question at a time.
- `notebooks/batched_training_t4.ipynb` (~50 min on a T4): `base.yaml` with
  B = 8 for 60 updates (seed 1, progress chart every 10), compared on the same
  200 questions with the noise floor's three seeds at one question per update
  (sampled strict accuracy 46.4% ± 2.0) and answer by answer with seed 1. It
  also reports seconds per update and per question. `base.yaml` keeps B = 1
  until that result is in.
- T4 result (seed 1, 2026-12-16): B = 8 reached 53.2% sampled and 66.5% greedy
  strict accuracy after 60 updates, against 46.4% ± 2.0 and 59.2% ± 2.8 for one
  question per update (three seeds), at 27 s per update against about 8. One seed
  cannot separate the setting from the seed (p ≈ 0.10), so `base.yaml` keeps B = 1
  until seeds 2 and 3 are in (docs/RESULTS.md).
- `grpo.stats.welch_test` (with `t_sf` and `t_quantile`): Welch's two-sample t-test
  for comparing two configs from a few seeds each, with the t distribution's
  p-value and 95% interval (the normal approximation is far too confident with three
  runs a side). Checked against reference values; two new mutations.
- `notebooks/batched_seeds_t4.ipynb` (~70 min on a T4): seeds 2 and 3 with B = 8.
  It reuses seed 1's run after checking that its settings match and that no existing
  code under `src/` changed since it ran (code appended at the end of a file is
  allowed), and uses seed 1's library versions and base-model evaluation; otherwise
  it trains seed 1 too. Decision rule fixed in the notebook: `base.yaml` switches to
  B = 8 if the three seeds' sampled strict accuracy is higher than the one-question
  seeds' with Welch's t-test, two-sided p < 0.05.
- `notebooks/batched_training_t4.ipynb`: changing the number of updates or the chart
  settings now reruns the training stage (before, only the seed or B did).
- **`base.yaml` learns from 8 questions per update** (`training.questions_per_step:
  8`; T4, 2026-12-17, docs/RESULTS.md). Three seeds each: sampled strict accuracy
  53.5% ± 0.6 against 46.4% ± 2.0 for one question per update after 60 updates,
  +7.1 pp (95% CI +2.6 to +11.6), Welch p = 0.018, meeting the rule fixed before
  the run; greedy strict accuracy 63.7% ± 2.5 against 59.2% ± 2.8 (p = 0.10, not
  shown). The cost is about 28 s per update instead of 8. The new `base.yaml` is
  exactly the configuration tested (same training fingerprint). `run6.yaml` keeps
  one question per update (its fingerprint is unchanged); `gated.yaml` and
  `smoke.yaml` inherit 8, so the GPU smoke run checks memory at the real batch size.
- `grpo diagnose`'s run-time estimate multiplies the timed one-question step by the
  questions per update (an upper bound for batched updates, which sample in one
  call; the report says so). A new mutation checks it.
- The before/after plot's title counts updates and, with B > 1, their questions.

**Corrected objective (roadmap step 3)**
- Three switches in `algorithm`, each removing a known bias of the published GRPO
  objective. All default to the published form, so `base.yaml` and `run6.yaml` keep
  their training fingerprints and train exactly as before:
  - `advantage: group_mean` (Dr. GRPO): A = r - mean, in reward units. With
    `group_std`, one right answer (1.0) among five wrong ones and one wrong answer
    with a 0.1 format bonus among five without both get +2.04; with `group_mean`,
    +0.83 and +0.083.
  - `loss_normalisation`: `answer` (GRPO, 1/|o_i| per answer: an 8-token wrong
    answer is pushed down a quarter as much per token as a 2-token one), `token`
    (DAPO: every token of the group alike) or `constant` (Dr. GRPO: every token
    weighs 1/(G * max_new_tokens) in every group).
  - `kl_estimator`: `k3` (GRPO) or `k2`. Differentiating k3 gives the gradient of
    the forward KL(ref || pi); the importance-weighted k2 term's gradient is that of
    KL(pi || ref), the KL the objective names, on- and off-policy. Checked exactly
    by enumerating a five-token policy, where the two push one token in opposite
    directions. The logged KL is k3's value either way.
- `configs/unbiased.yaml`: `base.yaml` with all three switched on; not yet validated.
- The new loss arguments are passed only when set away from their defaults, so a
  loss registered with the older signature (`epsilon`, `beta`) keeps working and
  fails loudly if asked for a setting it cannot honour.
- `tools/same_training.py REF`: trains the CPU stand-in model with an earlier
  commit's code (in a temporary git worktree) and with this one, from the same
  resolved settings, and compares the adapter, history and evaluation bit for bit.
  Today's default path is identical to the code that trained the 8-question seeds
  (042328f, 5d59815) and to `main`.
- `notebooks/objective_t4.ipynb` (~1 h 45 min on a T4): `unbiased.yaml` with seeds
  1-3, compared with the three 8-question `base.yaml` runs already on Drive, which
  are reused only if their settings match and `same_training.py` passes against
  their commit (else retrained). Decision rule fixed in the notebook: `base.yaml`
  switches if the lower end of the 95% Welch interval for (corrected - current)
  sampled strict accuracy is above -2 points (non-inferiority); greedy accuracy,
  format, lengths of right and wrong answers, the KL reached and the time per
  update are reported with it.
- 18 tests (`tests/test_objective.py`, `tests/test_same_training.py`) and 7 mutations.
- T4 result (2026-12-17, docs/RESULTS.md): `unbiased.yaml` reached 48.4% ± 1.1 sampled
  strict accuracy against 53.5% ± 0.6 for `base.yaml` (−5.1 pp, 95% CI −7.4 to −2.9,
  Welch p = 0.005), so by the rule fixed in the notebook `base.yaml` keeps the
  published objective. Wrong answers were 1.7 tokens shorter (p = 0.03) and the KL
  41% lower (p = 0.006); the run does not separate the corrections from the
  relatively stronger KL pull at the same β. Both reference checks passed, so the
  three `base.yaml` runs were reused.
- `grpo.algorithm.advantages.matched_beta`: the KL coefficient that gives mean-centred
  advantages the KL strength `group_std` advantages had. For a group with reward
  spread s, GRPO's loss at beta is exactly the mean-centred loss at beta * (s + 1e-4)
  divided by (s + 1e-4) (a new exact test); one coefficient matches it on average:
  beta * (mean s + 1e-4), s pooled over the groups with a learning signal in a run's
  metrics.jsonl. Two new mutations.
- `notebooks/objective_matched_t4.ipynb` (~1 h 45 min on a T4): the one follow-up.
  `unbiased.yaml` with only beta changed, to the matched value computed from the three
  `base.yaml` runs' logs before training, seeds 1-3; the same reference checks and the
  same rule (adopt if the 95% Welch interval's lower end is above -2 points), plus the
  comparison with the first corrected runs (beta 0.04). If it fails, the corrections
  stay off.
- **`base.yaml` uses the corrected objective** (T4, 2026-12-18, docs/RESULTS.md):
  `advantage: group_mean`, `loss_normalisation: constant`, `kl_estimator: k2`,
  `beta: 0.0123` (0.04 x (mean spread 0.308 + 1e-4), from the published-objective runs'
  logs). Three seeds each: 53.2% +/- 0.8 sampled strict accuracy against 53.5% +/- 0.6
  for the published objective, -0.3 pp (95% CI -1.97 to +1.3, Welch p = 0.59), inside
  the rule's -2-point margin by 0.03; +4.8 pp over the same objective at beta 0.04
  (p = 0.005), so the coefficient, not the corrections, had cost the accuracy.
  Greedy -1.0 pp (p = 0.65); KL 0.060 against 0.052 per token. The new `base.yaml` is
  exactly the tested configuration (same training fingerprint).
- `configs/published.yaml`: GRPO's objective as published, the earlier `base.yaml`
  (same training fingerprint, 80fee1b0a60e), the reference of every comparison up to
  now. `run6.yaml` and `unbiased.yaml` state their objective and beta explicitly and
  keep their fingerprints; `gated.yaml`, `smoke.yaml` and the ablations inherit the
  corrected objective. `objective_t4.ipynb` and `objective_matched_t4.ipynb` compare
  against `published.yaml`, and check reference runs with its settings.

**Reward contract (roadmap step 4)**
- `tests/test_rewards.py`: the contract as a property. Wherever the strict parser
  reads an answer, `correct_gated` pays exactly what `correct_graded` pays;
  elsewhere correctness earns nothing. Plus the worked example: for a label of
  5.088, "...so revenue is 5.088 million." earns 1.0 under `base.yaml` (1.1 with the
  tag) and 0 under `gated.yaml`; "Answer: 5.0" earns 0.375 under both.
- `grpo.evaluation.coarse_rounding` (TECH_DEBT A4): per question type, the wrong
  greedy answers that are the label rounded to one decimal or a whole number (e.g.
  $2.5B for $2.53B, which the 0.5% tolerance rejects). Two mutations.
- `notebooks/reward_t4.ipynb` (~1 h 45 min on a T4): `gated.yaml` with seeds 1-3
  against the three `base.yaml` runs of `objective_matched_t4.ipynb` (the corrected
  objective), reused after the settings and `same_training.py` checks (identical
  against 7bf9b72). Rule fixed in the notebook: adopt the gated reward if the lower
  end of the 95% Welch interval for (gated - graded) sampled strict accuracy is
  above -2 points. Reports format, the loophole rate (lenient minus strict
  accuracy), greedy accuracy, lengths, the KL and the rounding check.
- T4 result (2026-12-18, docs/RESULTS.md): `gated.yaml` 53.8% +/- 1.7 against
  53.2% +/- 0.8 for `base.yaml`, +0.6 pp (95% CI -3.0 to +4.1, Welch p = 0.64):
  inconclusive, so `base.yaml` keeps `correct_graded`. The loophole rate fell from
  1.2% to 0.1% of samples; format compliance was 100% in all runs. Coarse rounding
  (TECH_DEBT A4) is not a problem: none of the wrong answers is the label rounded to
  one decimal, at most 4 of 200 a whole number; A4 is closed with no dataset change.

**Production polish (roadmap step 5)**
- One forward pass less per update: at μ = 1 with no dropout anywhere in the model
  (`grpo.algorithm.step.one_pass`), the "old" log-probabilities are the update's own,
  detached, instead of a separate pass (as TRL's GRPO does with one iteration), in
  `grpo_step` and `grpo_batch_step`. ρ is then 1 by construction. On the CPU, training
  is identical to `main` bit for bit (`tools/same_training.py` with one and eight
  questions per update, and `run6.yaml`, which keeps the separate pass because of its
  dropout). The answer-token entropy, telemetry only, is computed without a graph.
- `grpo export RUN_DIR [--out DIR] [--merged] [--no-verify] [--check N]` (TECH_DEBT C4):
  the trained adapter as a standard peft adapter (`adapter_config.json`,
  `adapter_model.safetensors`, the tokenizer), optionally merged into a standalone
  model, and `export.json`. It reloads what it wrote onto a fresh base model
  (`grpo.model.load_base_model`, factored out of the `hf_lora` loader) and compares
  next-token logits (adapter to 1e-5, merged model to 1e-3) and greedy answers, decoded
  as the evaluation decodes, with the trained policy on held-out questions, and records
  those answers. It refuses runs that are not finished Hugging Face runs and merging
  into 4-bit weights.
- `tools/check_export.py EXPORT_DIR`: loads an export with transformers + peft alone (no
  code from this project) and checks that it reproduces the recorded answers.
- `tools/same_training.py --real` keeps the config's own model and lets the runs use the
  GPU, reporting each run's training minutes and device and the largest adapter
  difference; `--repeat` trains the earlier code twice, to tell a difference from the
  GPU's own run-to-run noise.
- Not done, on purpose: log-probabilities via the chosen logit minus `logsumexp`. The
  current `log_softmax` is already numerically stable; the change would only save
  memory 0.5B does not need and would end the bit-for-bit match with earlier runs
  (TECH_DEBT C3).
- `notebooks/polish_t4.ipynb` (~45 min on a T4): reads |ρ − 1| from six earlier runs'
  logs, trains 10 updates of `base.yaml` before and after the change (and the earlier
  code twice) with `same_training.py --real --repeat`, and exports `matched_s1` and
  reloads it with transformers + peft alone.
- 10 tests and 6 mutations.
- T4 result (2026-12-19, docs/RESULTS.md): |ρ − 1| was exactly 0 in all 360 updates
  of six earlier runs, so skipping the pass is exact there. Ten updates with the code
  before and after differ by at most 6.4e-6 in the adapter, while the code before,
  trained twice with the same seed, differs from itself by 4.4e-6: GPU run-to-run
  noise (TECH_DEBT C7). 32.3 → 27.3 s per update (−15%). The export of `matched_s1`
  reproduces the trained model exactly (logit difference 0.0; merged model 2.4e-4),
  and transformers + peft alone give the same answers to 8 of 8 questions.

**Why answers are wrong (after the roadmap)**
- `grpo errors RUN_DIR ... [--out FILE] [--no-baseline]` (`grpo.evaluation.errors`):
  every strictly wrong greedy answer of finished runs, and of the base model's
  evaluation in `_baselines/`, sorted into one cause. The checks run in this order:
  no `Answer: <number>`; a named wrong formula on the question's own numbers (1%),
  for example dividing by the new revenue, the increase only, two of three quarters,
  or the worked example's 25; sign; scale (×10 to ×1000); a slip in a written
  calculation (`expression = result` off by more than 1%; percent conversions are
  not slips); a near miss within 2%; other. Reported per question type, with each
  wrong answer's text, label and how many of its 8 samples were right.
- `notebooks/errors_cpu.ipynb` runs it on the three `base.yaml` runs, with no GPU.
- 20 tests and 2 mutations.
- After reading the 311 wrong answers of the first run (`errors_cpu.ipynb`): a slip is
  any written calculation off by more than the answer tolerance (0.5%, was 1%); "≈",
  "≅" and "~=" read as "="; a slip the text shows comes before a formula match; each
  wrong answer's setup (its first calculation from the question's numbers) evaluated
  exactly, with `calculator_right` and a column in the tables. 11 tests and 2
  mutations.
- Result (docs/RESULTS.md): all 224 wrong greedy answers of the `base.yaml` runs, and
  all 87 of the base model, set up the right calculation on the right numbers and
  compute it wrong (24 of 25 wrong sums off by exactly 1.0); a calculator on that setup
  would make every one right. Training removed the base model's 6 missing answer lines
  and fixed 18–27 questions per run, while breaking 8–12.

**Full-precision model**
- `base.yaml` loads the model in float32 without 4-bit quantisation
  (`load_in_4bit: false`, `dtype: float32`), pinned to
  `revision: 7ae557604adf67be50417f59c2c2f167def9a775`. On a T4 float32 was
  the fastest option (11.3 s per full-length step against 13.0 float16, 15.6
  bfloat16, 21.8 4-bit) and is the model exactly; 4-bit matched float32's
  greedy answer on 1 of 20 questions. `run6.yaml` keeps 4-bit.
- `grpo summarize --json FILE` writes the rows and the spread across seeds.
- The base-model evaluation cache (`_baselines/`) is keyed by `model.dtype`.
  Before, float32, float16 and bfloat16 shared one baseline, so a run in
  another precision would have compared its trained model against a baseline
  measured in a different precision (float16 answers differ from float32 on 3
  of 20 questions). No reported result was affected: every run so far differed
  in a setting the key already held, or used a fresh folder. At `auto` the key
  is unchanged; a float32 baseline cached before this change is measured once more.
- `notebooks/noise_floor_t4.ipynb` runs `base.yaml` under seeds 1, 2 and 3 on a T4
  (one resumable stage per seed, about 1.5 hours) and reports the spread. It
  refuses to start on code older than itself: an early run against `main`
  before this change was merged trained the 4-bit model, then failed at the
  spread stage on the missing `--json`.

**Phase 0 results and the precision check**
- Phase 0 ran on a Colab T4 (docs/RESULTS.md): Run 6 reproduced exactly on
  every deterministic number; strict accuracy was 10% before and after; Run
  6's evaluation decoding cost the base model 17 points of strict accuracy;
  its rollouts removed 3.6% of the policy's probability per token.
- The model commit is read from the Hugging Face cache (transformers 5 leaves
  `config._commit_hash` unset, so Phase 0 recorded null).
- Dtypes are counted by size, frozen and trainable apart (manifest
  `model.weights`); Phase 0's "unquantised float32" label counted tensors.
- `model.dtype` (auto | float32 | float16 | bfloat16) for every weight that is
  not 4-bit; "auto" is the previous behaviour and keeps old fingerprints.
- `grpo precision` and `notebooks/precision_t4.ipynb` compare 4-bit,
  bfloat16, float16 and float32 on identical work (speed, memory, NaN/inf,
  log-prob drift from float32, greedy agreement) and recommend the fastest
  sound one, with the `model:` lines for `base.yaml`.
- The noise floor ran on a T4 (docs/RESULTS.md): `base.yaml` in float32 under
  seeds 1, 2 and 3 changed strict accuracy by +2.7 ± 2.8 pp from 56.5%,
  significant in no seed; the 4-bit model went from 28.5% to 43.3% on average.
  At this noise, three seeds per config detect differences of about 8.5 pp.

**Resuming after a disconnect**
- Training saves a checkpoint every `training.checkpoint_every` steps
  (default 10): adapter, AdamW moments, every RNG, history, metrics and
  counters, written atomically, with the previous checkpoint kept. An
  interrupted run resumes there. On CPU the resumed run is bit-for-bit the
  uninterrupted one, tested by killing a run and by killing the whole
  notebook mid-training. An unreadable newest checkpoint falls back to the
  previous one; one written under other settings is ignored.
- Evaluation saves its records and RNG state every `evaluation.save_every`
  questions and resumes with identical records, pass@k included.
- `grpo diagnose` saves after each section and skips finished sections on a
  rerun (`--fresh` starts over).
- The save cadences are left out of every fingerprint: fingerprints of all
  existing configs are unchanged, so earlier cached stages stay valid.
- `adapter.pt`, `train.json` and cached stage results are written atomically.
- `grpo.notebook.StageRunner` (standard library only) runs long notebook work
  as stages: progress on Drive, one process per stage, streamed and saved
  logs, a heartbeat, retries for network errors, hints for out-of-memory and
  a lost Drive mount, validation of outputs, the code pinned to the commit
  the run started with, and stages that die with the kernel instead of
  orphaning on the GPU.
- `notebooks/phase0_t4_diagnostics.ipynb` runs the phase 0 stages on it: after
  a disconnect, Runtime → Run all skips finished stages and continues the
  running one. Later sessions install the first session's library versions
  (`constraints.txt`), every session's environment is recorded, and
  `DRY_RUN = True` rehearses everything on a CPU runtime.

**Answer checking**
- Answers are correct within 0.5% of the label (`task.tolerance_mode:
  relative`, `task.rel_tolerance`), with a small floor near zero (±0.05 points
  for a percentage). The fixed tolerances of Run 6 (±$0.10, ±0.5 points) were
  up to 4% of a small answer: they credited probe A4's 4.8 × 1.06 = 5.184 for
  5.088, 99% of projections computed with a growth rate one point off and 98%
  of sums 0.1 off. Under the new rule those slips are all rejected, and every
  correct answer, exact or rounded to two decimals, still passes.
  One rounding is now rejected: projections rounded to one decimal ($2.5B for
  $2.53B). `tools/tolerance_study.py` prints both rules side by side;
  `run6.yaml` keeps the absolute rule (`tolerance_mode: absolute`) and scores
  exactly as before (0 differences in 23,500 checks).
  The tolerance is shared by the reward and the evaluation, so base-model
  numbers under `base.yaml` change again.
- The format reward and the format metric count an answer as formatted only
  when the strict parser reads an `Answer: <number>` from it
  (`task.strict_format`). The tag alone ("The Answer: is 7 then 8",
  "**Answer:** 25") used to earn the bonus while `correct_gated` and strict
  accuracy read no answer from the same text. In the golden test's group, 2 of
  6 answers were such tags; the test now builds Run 6's reward explicitly.
  `run6.yaml` keeps the tag check (`strict_format: false`), so its format
  numbers stay comparable with the reported 61.7% → 20.0%.
- The number parser reads thousands separators ("Answer: $1,234.50" was read
  as 1), a Unicode minus ("Answer: −5.2" had no strict answer and the fallback
  read +5.2) and a minus before the dollar sign ("-$5.2"). On random texts
  without these patterns it reads exactly what Run 6's parser read
  (`test_parser_changes_nothing_else`). No label in today's dataset reaches
  1,000 (the largest is 50); 44 of `base.yaml`'s 650 labels are negative, so
  the minus matters if the model writes "−".
  `run6.yaml` keeps the old parser (`legacy_parser: true`); with all three
  legacy options it scores 20,000 random texts exactly as the code before
  this change did.

**Comparing runs**
- `grpo sweep CONFIG ... --seeds 1 2 3` runs each config once per training seed
  (directories `<name>_s<seed>`); `make noise-floor` does this for `base.yaml`.
  The summary adds the mean, sd and range of the change across seeds.
- The summary table reports strict accuracy, the McNemar p-value and the
  Holm-adjusted p-value across the runs in the table.
- A sweep reloads the model when the seed changes: the seed also draws the LoRA
  A initialisation, so reusing a model loaded under another seed made a sweep
  run differ from the same config run alone.

**Phase 0: measuring the real model**
- `grpo diagnose CONFIG` (`make diagnose`) reports, in one JSON file: GPU,
  CUDA and library versions; the Hugging Face commit loaded (to pin as
  `model.revision`) and parameter dtypes; the model's own `generation_config`;
  the sampling gap (per answer token, total variation and KL between the
  policy and the distribution `generate` actually sampled from, and the mass
  the filters cut off; 0 when on-policy); greedy accuracy and format with the
  config's evaluation decoding and with plain greedy; seconds per GRPO step for
  G = 6 and 12 with 4-bit and unquantised weights; and a wall-clock estimate.
- `notebooks/phase0_t4_diagnostics.ipynb` runs the checks, the GPU smoke run,
  `grpo diagnose` on `run6.yaml` and `base.yaml`, and the Run 6 reproduction
  on a Colab T4, and writes one summary JSON to Google Drive.

**Testing**
- 47 mutations (25 new). Two entries had gone stale when the step was edited for
  telemetry; `test_every_mutation_still_applies` now fails fast when that happens.
- Every maintained notebook's Python cells must compile, and the `grpo`
  commands and configs they name must exist.

## 2.0.0 — modular architecture

The GRPO update is unchanged: on identical inputs the refactored step reproduces
the loss, KL, clip fraction and updated weights of 1.1.0 (exactly on the same
machine, within float32 noise across CPUs;
`test_update_matches_the_original_implementation`).

**Structure**
- Split into `data` (tasks), `rewards` (components + composite), `algorithm`
  (advantages, losses, rollout, step), `model`, `training`, `evaluation`,
  `experiment`, `tracking`, `stats`, with registries for tasks, reward
  components, advantage estimators, losses and model loaders.
- The GRPO step no longer knows the task: it takes prompt ids, a sample and a
  reward object. Task-level telemetry moved to the training loop.
- One CLI, `grpo` (`validate`, `config`, `run`, `sweep`, `summarize`, `ask`),
  replaces the four scripts.
- Nested YAML config with `extends:` and `--set section.key=value` overrides.
- One directory per run with resolved config, manifest (fingerprints, library
  versions, git commit), `metrics.jsonl`, and fingerprinted stage caches; base
  model evaluations shared across runs.
- A tiny CPU stand-in model (`model.loader: tiny`, `configs/cpu_smoke.yaml`)
  runs the whole pipeline in seconds; an integration test runs the real
  Hugging Face + peft path on a tiny locally built Qwen2.

**Fixes**
- Dataset version 2: growth (and margin) labels computed from the numbers the
  question shows. Version 1, which produced Run 6, is kept and reproduces the
  original dataset byte for byte.
- Before/after comparisons are paired: per-question records are saved and
  tested with exact McNemar (binary metrics) and a paired bootstrap
  (continuous metrics). The single-proportion "SE" verdicts are gone.
- The training cache is keyed by a fingerprint of every setting that affects
  training, not by run name.
- Evaluation seeds its own pass@k sampling (`experiment.seed`).
- Generation stops on every stop token the model uses (tokenizer EOS plus
  generation config), not only the tokenizer's EOS.
- Loss, gradient norm and mean reward are logged every step.

**Corrections to reported results** (docs/RESULTS.md, docs/LESSONS.md)
- Run 6 significance restated as paired tests; 1-step and 2-step gains are not
  established on their own.
- 11 of Run 6's 60 held-out labels are inconsistent with their question.
- Probe A4 was credited for wrong arithmetic within the ±$0.10 tolerance.

**Migration from 1.1.0**

| 1.1.0 | 2.0.0 |
|---|---|
| `python scripts/run_pipeline.py --config configs/default.yaml` | `grpo run configs/run6.yaml` |
| `configs/recommended.yaml` | `configs/gated.yaml` |
| `python scripts/validate.py` | `grpo validate` |
| `python scripts/compare.py ...` | `grpo ask CONFIG --question ...` |
| `python scripts/run_experiments.py` | `grpo sweep configs/base.yaml configs/ablations/*.yaml` |
| `reward_arm: graded` | `reward.components: [correct_graded, format]` |
| `lam`, `kappa`, `format_weight` | component `params` and `weight` |
| `n_steps`, `eval_n`, `eval_k`, `window` | `training.steps`, `evaluation.n`, `evaluation.k`, `training.window` |
| `results/<config>/main.json`, `adapters/main.pt` | `results/<name>/train.json`, `adapter.pt` |
| `RewardRegistry`, `make_registry(arm)` | `CompositeReward`, `build_reward(config, task)` |
| `grpo.engine` | `grpo.algorithm` |
| `FinancialReasoningDataset` | `FinancialTask` (`task.version`) |

## 1.1.0 — repository release
- Refactored the master notebook into the `grpo` package with a CLI, configs, and docs.
- **Added** `graded_gated` reward arm, closing the parser-fallback loophole behind the format collapse (unvalidated).
- **Added** `lora_dropout` config and `max |ρ−1|` telemetry, which pinned down why clip fraction was 0.0038 instead of 0 at μ=1.
- **Added** fingerprinted caching: a cached evaluation is reused only if every setting affecting it is unchanged.
- **Added** 89 CPU tests, including end-to-end runs of the real pipeline and scripts on a tiny model; mutation-tested against all twelve historical bugs.
- **Fixed** `get_logger` ignoring a new log file once any handler existed.
- **Fixed** subgroup standard errors using the overall n (1-step significance was overstated: 5.4 → 3.3 SE).
- **Corrected** two claims: truncation did not cause the baseline drop; λ = 0.6's accuracy cost is 0.95 SE, not 1.2 SE.

## 1.0.0 — master notebook (Run 6)
- Explicit adapter-state machine replacing peft's single-use `disable_adapter()`.
- Validation test 7: the reference policy must differ from the policy once trained.
- Result: accuracy 16.7% → 43.3% (+26.7 pp, 4.1 SE); format 61.7% → 20.0%.

## 0.5.0 — adversarial runs
- λ = 0.6, β = 0 and format-weight 1.0 against a control. Three detector architectures failed on real data; one because partial-credit telemetry was measured at each run's own λ.

## 0.4.0 — reward ablation
- Binary vs graded vs graded-without-format. Degenerate groups 3.3% → 0.0%.

## 0.3.0 — reward registry
- Graded correctness, the λ < 0.5 bound, affine-invariance demonstration, offline validation.

## 0.2.0 — GRPO on Qwen2.5-0.5B
- 4-bit + LoRA, reference model by adapter toggling. The first run stalled at 0% format; a one-shot prompt fixed it: 27.5% → 52.5%.

## 0.1.0 — toy model
- From-scratch GRPO on a 600K character-level model: format learned, correctness 0% across 300 steps.
