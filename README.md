# GRPO from First Principles

**A small, verified, modular implementation of Group Relative Policy Optimization (the RL algorithm behind DeepSeekMath and DeepSeek-R1), applied to verifiable financial reasoning on Qwen2.5-0.5B-Instruct.**

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![pytorch](https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c) ![license](https://img.shields.io/badge/license-MIT-green) ![tests](https://img.shields.io/badge/tests-399-brightgreen)

No TRL and no wrappers: rollouts, rewards, group-relative advantages, the clipped surrogate, the KL penalty to a reference policy and the update are written out and tested. Tasks, reward components, advantage estimators, losses and model loaders are registered by name and chosen in a YAML file, so a new experiment changes one block of config and at most one function. It trains on a free Colab T4 in about 16 minutes.

---

## Results so far

One reported run (Run 6, `configs/run6.yaml`): 60 GRPO steps, one seed, 60 held-out questions, greedy decoding. Both models answered the same questions, so the tests are paired.

| metric | base Qwen | after GRPO | change | paired test |
|---|---|---|---|---|
| Overall accuracy | 16.7% | **43.3%** | **+26.7 pp** | significant under any pairing (McNemar p ≤ 0.011) |
| 1-step accuracy (n=23) | 21.7% | 56.5% | +34.8 pp | not established alone (p between 0.008 and 0.096) |
| 2-step accuracy (n=37) | 13.5% | 35.1% | +21.6 pp | not established alone (p between 0.008 and 0.096) |
| **Format compliance** | **61.7%** | **20.0%** | **−41.7 pp** | significant under any pairing (p ≤ 0.0005) |
| pass@1 / pass@6 (sampled) | 15.8% / 48.3% | 24.4% / 58.3% | +8.6 / +10.0 pp | weak |

Run 6 did not save per-question results, so the p-values are given as the range over every pairing consistent with the totals; the pipeline now saves them.

**Re-examined on a T4 (phase 0, 2026-12-14).** The rebuilt pipeline reproduces every number above except sampled pass@6 (the original evaluation was not reseeded). It also measures what Run 6 could not: **strict accuracy** (the right number *and* the `Answer:` line) was **10.0% before and 10.0% after** (McNemar p = 1), so the gain is entirely in lenient scoring. And the base model was handicapped twice: by the inherited repetition penalty (strict accuracy 10% with it, 27% without, on 30 questions) and by 4-bit weights (6 of 20 correct against 11 of 20 in float32). New experiments use the corrected settings; details in [`docs/RESULTS.md`](docs/RESULTS.md).

**With the corrected settings (noise floor 2026-12-15, re-scored 2026-12-16).** In full precision the untrained model scores **56.5%** strict on 200 held-out questions, above every 4-bit model after training (37.0–47.5% over three seeds). Sixty GRPO steps then change its greedy answers by **+2.7 ± 2.8 pp** across seeds 1, 2 and 3, significant in none; much of the gain seen on the 4-bit model was compensating for quantisation. But the share of the policy's **own sampled answers** that are strictly correct doubles, from **23.2% to 46.4%** (+23.2 ± 2.0 pp, significant in every seed): training made the model much more consistent, and its single best guess only a little better. That sampled strict accuracy is now the primary metric. **Learning from 8 questions per update** instead of one (2026-12-17) raised it to **53.5% ± 0.6** after the same 60 updates (+7.1 pp, Welch p = 0.018, three seeds each), at about 28 s per update instead of 8; `base.yaml` now does that. **The corrected GRPO objective** (2026-12-18: mean-centred advantages, every token weighted alike, the KL term's gradient that of KL(π ‖ ref)) matched it, 53.2% ± 0.8 (−0.3 pp, 95% CI −2.0 to +1.3), once β was set to keep the KL pull's relative strength (0.0123); at the published β 0.04 it was 5.1 pp worse. `base.yaml` now uses it; `published.yaml` keeps GRPO as published.

**What this shows.** On the four training templates the model's default answer is right much more often, mostly by choosing better formulas (e.g. one year of growth instead of ten). It also learned to drop the required `Answer:` tag: the parser's fallback ("last number in the text") let it earn the correctness reward without the format, so correctness starved format. The fix (`correct_gated`, `configs/gated.yaml`) has **not yet been validated** by a training run.

**What this does not show.** General reasoning: four synthetic templates, one seed, held out by index rather than by question type. Also, 11 of the 60 held-out labels in that run's dataset cannot be derived from their own question (a generator bug, fixed in dataset version 2); the comparison is still fair because both models faced the same labels, but the absolute accuracies are understated. Details: [`docs/RESULTS.md`](docs/RESULTS.md).

---

## Quickstart

**CPU: tests, validation and a full pipeline run on a tiny stand-in model (no download, about a minute)**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
make test        # the test suite
make validate    # reward properties and GRPO math checks
make check       # the whole pipeline with the tiny CPU model; numbers meaningless
```

**GPU (a Colab T4 is enough)**

```bash
pip install -e ".[train,dev]"
make smoke       # a few minutes: every stage on the real model
make reproduce   # Run 6 (configs/run6.yaml)
make base        # the current method (float32, 8 questions per update, the corrected objective) on the corrected dataset (configs/base.yaml)
make gated       # the unvalidated fix for the format loophole (configs/gated.yaml)
make ablations   # base + reward and lambda ablations, then a summary table
```

On Colab, open [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb).

**Ask one question to the base and the trained model**

```bash
grpo ask configs/run6.yaml --samples 6 \
  --context "Current annual revenue is \$4.8B with a 6% annual growth rate." \
  --question "What is the projected revenue in \$B for next year?" \
  --answer 5.09 --answer-type dollar
```

---

## How it works

```
question ──> one-shot prompt (the output contract the reward checks)
         ──> sample G=6 answers at T=1.0          the only source of exploration
         ──> reward = 1.0·correctness + 0.1·format
         ──> A_i = (r_i − mean) / std              the group mean replaces PPO's critic
         ──> skip if all six tie                   zero spread = zero information
         ──> mask to the answer tokens             positions plen−1 .. L−2
         ──> log-probs: reference (adapter zeroed), rollout, current
         ──> loss = −mean[min(ρA, clip(ρ)A) − β·KL], length-normalised
         ──> update the LoRA adapters only
```

$$\mathcal{J}(\theta)=\mathbb{E}\Big[\tfrac{1}{G}\textstyle\sum_{i}\tfrac{1}{|o_i|}\sum_{t}\big(\min(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1\pm\epsilon)\hat A_i)-\beta\,\mathbb{D}_{KL}\big)\Big],\qquad \hat A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)}$$

The group mean is a Monte-Carlo estimate of the policy's expected reward on that question: an unbiased baseline that costs nothing, which is what lets GRPO drop PPO's value network. With one update per group (μ = 1), ρ = 1 exactly and the update is REINFORCE with that baseline plus the KL pull. Every term maps to one function: [`docs/METHOD.md`](docs/METHOD.md).

---

## Repository layout

```
configs/            base.yaml (every setting, documented), published.yaml, run6.yaml,
                    gated.yaml, unbiased.yaml, smoke.yaml, cpu_smoke.yaml, ablations/
src/grpo/
  config.py         typed config sections; YAML with extends and --set overrides
  registry.py       name -> implementation lookup: the extension mechanism
  data/             tasks: questions, prompt, answer parser, verifier, probe questions
  rewards/          reward components and their weighted, fault-isolated combination
  algorithm/        advantage estimators, losses, rollouts, the GRPO update step
  model.py          the LoRA policy (adapter state machine) and model loaders
  testing.py        tiny CPU stand-in model for tests and cpu_smoke
  training.py       the training loop: telemetry, metrics stream, fingerprinted checkpoint
  evaluation/       held-out evaluation, base-vs-trained probe, paired comparison, report,
                    why answers are wrong (`grpo errors`)
  experiment.py     run directories, manifests, cached stages, pipeline, sweeps
  tracking.py       run log and metrics.jsonl
  stats.py          pass@k, McNemar, paired bootstrap, Holm, window means, Welch t-test
  validation.py     mathematical checks of the update
  diagnostics.py    phase 0 measurements on the real model and GPU (`grpo diagnose`)
  notebook.py       resumable notebook stages: progress on Drive, rerun skips finished work
  precision.py      4-bit vs bfloat16 vs float16 vs float32 on this GPU (`grpo precision`)
  export.py         a trained run as a standard peft adapter or merged model (`grpo export`)
  cli.py            the `grpo` command
tests/              CPU test suite (+ an optional Hugging Face integration test)
docs/               ARCHITECTURE, METHOD, RESULTS, LESSONS, TECH_DEBT, LEARNING_NOTES
notebooks/          quickstart_colab.ipynb; phase0_t4_diagnostics.ipynb; precision_t4.ipynb; noise_floor_t4.ipynb; batched_eval_t4.ipynb; sampled_eval_t4.ipynb; learning_curve_t4.ipynb; batched_training_t4.ipynb; batched_seeds_t4.ipynb; objective_t4.ipynb; objective_matched_t4.ipynb; reward_t4.ipynb; polish_t4.ipynb; errors_cpu.ipynb; archive/ (Run 6)
tools/              mutation_test.py (reintroduce historical bugs); same_training.py (does a code change
                    leave training unchanged?); check_export.py (reload an export with transformers
                    + peft alone); tolerance_study.py
```

### What each module does

- **`config`**: eight frozen sections (`experiment`, `model`, `task`, `reward`, `algorithm`, `sampling`, `training`, `evaluation`). Unknown keys, invalid values and unregistered component names are rejected when a config is loaded, before any GPU time is spent.
- **`data`**: a `Task` owns its questions, chat prompt, answer parser (`parse`, with a `strict` mode), verifier (`verify`), format check and probe questions. `FinancialTask` generates four templates (growth, margin, sum of quarters, projection); `task.version: 1` is the generator behind Run 6, `version: 2` asks the same questions with labels computed from the numbers shown.
- **`rewards`**: components are factories `(task, **params) -> fn(text, sample)`: `correct_binary`, `correct_graded` (partial credit λ·exp(−rel_err/κ)), `correct_gated` (credit only with the `Answer:` contract) and `format`. `CompositeReward` sums them with weights, isolates failures (a crashing or NaN component scores 0 and is counted) and reports per-component variance.
- **`algorithm`**: `group_std` and `group_mean` advantages, the `grpo` loss (switches: `loss_normalisation` answer/token/constant, `kl_estimator` k3/k2; `matched_beta` converts β between the two advantages), batched group sampling, stop-token-aware lengths, the completion mask, per-token log-probs for the current and reference policies, `grpo_step` (one question per update) and `grpo_batch_step` (the mean gradient of B questions, `training.questions_per_step`). It never looks inside a sample.
- **`model`**: `Policy` owns every adapter transition (`snapshot`, `restore`, `reset`, re-enterable `use_base`); the reference policy is the pristine adapter (LoRA B = 0 *is* the base model). Loaders: `hf_lora` (Hugging Face + peft; `base.yaml` loads the full-precision float32 model, `run6.yaml` the 4-bit one) and `tiny`.
- **`training`**: one GRPO update per `training.questions_per_step` scheduled questions (8 in `base.yaml`); arm-independent telemetry (exact correctness from the task, partial credit at a fixed λ, truncated answers, answer-token entropy, groups with no correct answer); NaN/inf updates skipped and counted; `metrics.jsonl` streamed per step; the adapter is reused only if the training fingerprint matches.
- **`evaluation`**: sampled strict accuracy (the headline metric), greedy held-out accuracy (strict and lenient), format and pass@k with one record per question; the base-vs-trained probe; paired McNemar / bootstrap comparison; plots and `report.md`.
- **`experiment`**: the end-to-end pipeline (validate → baseline → train → reference check → evaluate → compare → probe → report), run directories with manifests, shared baseline cache, sweeps over configs and seeds, and summaries.

Design and extension guide: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Configuration

Every setting is in [`configs/base.yaml`](configs/base.yaml) with a comment. Other configs extend it:

| config | purpose |
|---|---|
| `base.yaml` | the Run 6 method with every correction since: dataset version 2, on-policy sampling, evaluation's own decoding, LoRA dropout 0, 200 test questions with no repeats of training questions, answers checked to within 0.5%, 8 questions per update, and the corrected GRPO objective (mean-centred advantages, every token weighted alike, the k2 KL gradient, β 0.0123); the starting point for new experiments |
| `published.yaml` | `base.yaml` with GRPO's objective as published (group-std advantages, per-answer length normalisation, k3, β 0.04): `base.yaml` until 2026-12-18, the reference of every comparison up to then |
| `run6.yaml` | reproduces the reported run, including its known issues (dataset version 1, inherited decoding defaults, LoRA dropout 0.05, 60 test questions of which 7 repeat a training question, fixed tolerances of ±0.5 points and ±$0.10) |
| `gated.yaml` | `base.yaml` with `correct_gated` (no parser fallback: correctness pays only inside the `Answer: <number>` contract); on a T4 inconclusive against `base.yaml` (+0.6 pp, 95% CI −3.0 to +4.1), not adopted; for when format compliance drops |
| `unbiased.yaml` | the corrected objective at the published β 0.04: 5.1 pp worse than `published.yaml` on a T4, because the KL pull was relatively 2–3× stronger (at the matched β, `base.yaml`, it matched) |
| `smoke.yaml` | a few minutes' GPU check of every stage, at the real batch size |
| `cpu_smoke.yaml` | seconds on any CPU with the tiny model; used by `make check` and CI |
| `ablations/*.yaml` | binary reward, no format reward, λ = 0.6 violation |

```yaml
extends: base.yaml          # a new experiment lists only what differs
algorithm:
  mu: 2
reward:
  components:
    - {name: correct_gated, weight: 1.0, params: {lam: 0.3, kappa: 0.2}}
    - {name: format, weight: 0.1}
```

Any setting can be overridden on the command line: `grpo run configs/base.yaml --set algorithm.mu=2 --set experiment.name=mu2`. `grpo config CONFIG` prints the fully resolved config.

---

## Running experiments reproducibly

```bash
grpo run CONFIG [--set k=v ...] [--no-probes]   # one run
grpo sweep CONFIG CONFIG ... [--set k=v ...]    # several runs, then a summary table
grpo sweep CONFIG ... --seeds 1 2 3             # each config once per seed: the noise floor
grpo summarize RUN_DIR RUN_DIR ...              # summary table of finished runs
grpo evaluate CONFIG [--run-dir DIR] [--out FILE]  # evaluate the base model or a saved adapter
grpo diagnose CONFIG [--out FILE]               # model commit, sampling gap, step speed
grpo precision CONFIG [--out FILE]              # which weight precision to use on this GPU
grpo export RUN_DIR [--out DIR] [--merged]      # the trained adapter in the standard peft format
grpo errors RUN_DIR ... [--out FILE]            # every wrong greedy answer, sorted by cause
```

Each run writes `<output_dir>/<name>/` (the name defaults to the config file's stem): the resolved `config.yaml`, a `manifest.json` (settings fingerprints, library versions, git commit, command, hardware, the model commit and parameter dtypes actually loaded, time per stage, peak GPU memory), `run.log`, `metrics.jsonl` (one record per step: loss, gradient norm, KL, clip fraction, reward statistics, truncation, entropy, all-wrong groups, telemetry), `train.json`, `adapter.pt`, `eval_after.json` (with per-question records), `comparison.json`, `probes.json`, `report.md` and plots. Base-model evaluations are cached in `<output_dir>/_baselines/` and shared across runs with the same model (name, revision, 4-bit, precision), task and evaluation settings. `evaluation.batch_size` answers that many held-out questions per `generate` call (left-padded); 1 is the original one-at-a-time evaluation. On a T4, batches of 64 gave all 200 answers identical and cut the base-model evaluation from 13.6 to 5.7 minutes (`base.yaml` uses 64, `run6.yaml` 1). `grpo evaluate` re-scores the base model or a saved adapter under any evaluation settings, without retraining. With `evaluation.curve_every: N`, training also takes a held-out mini-test every N steps (the first `curve_n` questions, `curve_k` samples each) and before step 1: the progress chart, in `train.json`, `report.md` and `curve.png`; its random numbers are set aside, so training is identical with or without it.

**Using a trained model elsewhere.** `adapter.pt` is the project's own format. `grpo export RUN_DIR` writes the same weights as a standard peft adapter in `RUN_DIR/export/adapter` (with `--merged`, also a standalone model in `export/merged`), then reloads what it wrote onto a fresh base model and checks that it gives the trained policy's next-token logits and greedy answers on held-out questions. Loading it needs nothing from this project:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                            revision="7ae557604adf67be50417f59c2c2f167def9a775")
model = PeftModel.from_pretrained(base, "RUN_DIR/export/adapter")   # or, merged:
model = AutoModelForCausalLM.from_pretrained("RUN_DIR/export/merged")
tokenizer = AutoTokenizer.from_pretrained("RUN_DIR/export/adapter")
```

`python tools/check_export.py RUN_DIR/export` does exactly that and must reproduce the answers recorded in `export.json`.

Every stage is cached under a fingerprint of the settings that can change its output: re-running a config resumes, and changing a setting reruns exactly the stages it affects. Inside a stage, training saves a checkpoint every `training.checkpoint_every` steps and evaluation saves its progress every `evaluation.save_every` questions, so a run killed by a Colab disconnect resumes where it stopped (on CPU the result is bit-for-bit that of an uninterrupted run). Sampled generation on a GPU is not bitwise deterministic, so repeated runs are comparable rather than identical; greedy evaluation is deterministic.

**Comparing runs.** The headline metric is the **sampled strict accuracy** (`pass@1_strict`): the share of the policy's own samples (8 per question in `base.yaml`) that are correct *and* in the `Answer: <number>` format, compared with a paired z-test over questions. On the noise-floor runs it showed training with signal-to-noise 11.7 across seeds, against 1.0 for greedy strict accuracy, which is reported next to it (and is the headline for configs without samples). Lenient accuracy (with the parser fallback) is reported too, because the fallback let Run 6 earn correctness while format compliance collapsed. `base.yaml` evaluates 200 held-out questions, none of which repeats a training question; 60 questions detect a real 10-point difference only 31–58% of the time, 200 questions 88–100%. The summary table gives each run's paired p-value against the base model and the same p adjusted for the number of runs in the table (Holm), since five runs at p < 0.05 each have about a 23% chance that one looks significant by luck. `--seeds 1 2 3` (`make noise-floor`) repeats a config under three training seeds and reports the mean and spread of the change; a difference between configs smaller than that spread is not evidence, and with three seeds per config a real difference is detected reliably only at about three times the spread. The seeds share one base-model evaluation, because evaluation has its own seed (`evaluation.seed`).

---

## Extending

Register a function and name it in the config:

```python
from grpo.algorithm import ADVANTAGES

@ADVANTAGES.register("group_mean")          # centre only, no std division
def group_mean(rewards):
    return None if rewards.std() < 1e-6 else rewards - rewards.mean()
```

```yaml
algorithm:
  advantage: group_mean
```

The same pattern covers tasks (`grpo.data.TASKS`), reward components (`grpo.rewards.REWARD_COMPONENTS`), losses (`grpo.algorithm.LOSSES`) and model loaders (`grpo.model.MODEL_LOADERS`). Contracts and examples: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#extending).

---

## Testing

`make test` runs the suite on CPU without downloading a model. The tiny stand-in model drives the **real** step, training loop, evaluation, probe and CLI end to end. If `transformers` and `peft` are installed, an integration test also runs the real Hugging Face + peft path on a tiny, locally built Qwen2 (no 4-bit: bitsandbytes needs a GPU).

**The refactor did not change the algorithm.** A golden test checks that the update reproduces the loss, KL, clip fraction and updated weights recorded from the pre-refactor implementation (exactly on the machine that recorded them; within float32 noise, about 1e-7, on CPUs that take other kernel paths), and that dataset version 1 reproduces the original 500 questions byte for byte.

**Every historical bug is a regression test, and the suite is mutation-tested.** Each silent failure found during development was reintroduced into a copy of the code; the suite fails for every one:

| reintroduced bug | caught by (most direct test) |
|---|---|
| mask starts at `plen`, dropping the first generated token | `test_mask_regression_first_generated_token_is_scored` |
| flipped gradient sign | `test_gradient_direction` |
| advantage not divided by std | `test_advantages_are_centred_and_normalised` |
| naive KL estimator instead of k3 | `test_grpo_loss_uses_k3_not_naive_kl` |
| reference policy silently equals the policy (KL ≡ 0) | `test_reference_differs_when_trained_and_adapter_survives` |
| `[\d.]+` number regex | `test_malformed_number_does_not_crash` |
| NaN reward guard removed | `test_validation_suite_passes_and_rejects_unsafe_lambda` |
| cache restores metrics but not weights | `test_train_writes_metrics_and_caches_weights_not_just_metrics` |
| single-use context manager reused | `test_use_base_is_reentrant` |
| gated component re-enables the parser fallback | `test_gated_component_closes_the_format_loophole` |
| probe leaves the model at base after an error | `test_ask_both_restores_adapter_when_generation_raises` |
| ρ ≠ 1 at μ = 1 | `test_step_updates_only_lora_and_ratio_is_exactly_one` |
| the update reuses its own pass for the old log-probs even with dropout | `test_the_rollout_pass_is_kept_when_it_differs` |
| partial-credit telemetry measured at the training λ | `test_partial_credit_telemetry_ignores_the_training_lambda` |
| growth labels from the exact rate (dataset v2) | `test_version2_asks_the_same_questions_with_consistent_labels` |
| before/after compared unpaired | `test_compare_uses_paired_tests_and_flags_format_collapse` |
| training cache keyed by run name only | `test_changed_settings_invalidate_the_training_cache` |
| evaluation sampling not seeded | `test_evaluation_seeds_its_own_sampling` |
| stop detection uses only the tokenizer's EOS | `test_step_ends_answers_on_every_stop_token` |
| rollouts inherit the model's own sampling defaults (off-policy) | `test_decoding_kwargs_switch_every_filter_off_explicitly` |
| evaluation decodes with training's sampling settings | `test_evaluation_generates_with_its_own_decoding` |
| reference check runs in train mode (dropout hides a broken reference) | `test_reference_check_runs_in_eval_mode_so_dropout_cannot_hide_a_broken_reference` |
| NaN/inf guard removed (a bad update writes NaN into the adapter) | `test_nonfinite_loss_applies_no_update` |
| held-out questions that repeat a training question | `test_held_out_questions_never_repeat_a_training_question` |
| lenient accuracy as the headline metric | `test_verdict_is_on_strict_accuracy_not_lenient` |
| no correction for comparing many runs | `test_summary_holm_adjusts_across_runs_and_groups_seeds` |
| evaluation sampled with the training seed | `test_evaluation_seeds_its_own_sampling` |
| a sweep reuses a model loaded under another seed | `test_training_seed_does_not_move_the_baseline` |
| the phase 0 sampling gap compares the filtered distribution with itself (always 0) | `test_sampling_gap_is_zero_on_policy_and_measures_inherited_filters` |
| absolute answer tolerance by default (credits 5.184 for 5.088) | `test_tolerance_settings_reach_the_task` |
| relative tolerance that ignores the answer's size | `test_verify_answer_relative_tolerance_and_safety` |
| configs cannot choose the tolerance rule | `test_configs_choose_how_answers_are_checked` |
| format bonus for the tag alone ("The Answer: is 7 then 8") | `test_format_check_agrees_with_the_strict_parser` |
| `[\d.]+` number pattern in the new parser | `test_malformed_number_does_not_crash` |
| thousands separator ends the number ("1,234.50" read as 1) | `test_extract_answer` |
| Unicode minus dropped ("−5.2" read as 5.2) | `test_extract_answer` |
| resumed training draws other random numbers | `test_interrupted_training_resumes_bit_for_bit` |
| resumed training duplicates the steps logged after the checkpoint | `test_interrupted_training_resumes_bit_for_bit` |
| resumed evaluation draws other random numbers | `test_interrupted_evaluation_resumes_with_identical_records` |
| the checkpoint cadence invalidates cached stages | `test_checkpoint_cadence_never_changes_a_fingerprint` |
| the notebook reruns finished stages | `test_a_finished_stage_is_skipped_in_a_later_session` |
| the notebook retries every failure | `test_failure_stops_with_the_log_tail_and_a_rerun_continues` |
| a stage outlives the notebook kernel | `test_a_stage_dies_with_the_kernel` |
| the precision study compares a precision with itself | `test_precision_study_measures_and_resumes` |
| the precision recommendation ignores NaN/inf | `test_recommendation_is_the_fastest_sound_precision` |
| `model.dtype` ignored by the loader | `test_model_dtype_reaches_the_frozen_weights` |
| the model commit read from the config only (null in transformers 5) | `test_model_commit_is_read_from_the_hugging_face_cache` |
| dtypes counted by tensor, not by size | `test_dtypes_are_counted_by_size_not_by_tensor` |
| the export checks the trained model against itself | `test_export_check_catches_an_export_that_does_not_reproduce_the_policy` |
| the export writes an untrained adapter | `test_export_writes_a_standard_peft_adapter_that_reproduces_the_policy` |

93 of 93 mutations make the suite fail (`make mutation` reruns the check; `test_every_mutation_still_applies` fails fast if a refactor retires one). The golden test (`test_update_matches_the_original_implementation`) additionally catches every mutation of the update itself, on both AVX-512 and generic CPU kernels.

---

## Known gaps

Phase 0 has run on a T4 and reproduced Run 6 exactly, the precision check chose float32, and the noise floor is an sd of 2.8 pp of strict accuracy between seeds (docs/RESULTS.md). On greedy accuracy, three seeds per config detect only differences of about 8.5 pp, while 60 steps move it by about 3 pp. Two measurement steps fixed that: batched evaluation (13.6 → 5.7 minutes, identical answers) and the sampled strict accuracy (8 samples per question; training effect +23 pp with an sd of 2.0 pp across seeds, so three seeds detect about 6 pp). The progress chart (a held-out mini-test every N training steps, `evaluation.curve_every`) showed on a T4 that the gain comes in the first 60 steps (+30 points of sampled strict accuracy on its 64 questions, 69% of it by step 30) and that steps 60–120 add little (−2 points on the chart, at most +4 on the full evaluation), so `base.yaml` keeps 60 steps. The plateau is near what the model does consistently (sampled accuracy about 10 points below greedy), so further gains need better learning per step rather than more steps. Batched GRPO updates (`training.questions_per_step`: the mean gradient of B questions per update, roadmap step 2) are in `base.yaml` with B = 8: on a T4 they reached 53.5% ± 0.6 sampled strict accuracy after 60 updates against 46.4% ± 2.0 for one question per update (three seeds each, Welch p = 0.018, the rule fixed before the run), at about 28 s per update against 8. The spread across seeds was also smaller (0.6 against 2.0 points), which if it holds lets three seeds detect about 2 pp; it is not yet established. Roadmap step 3, the objective's three known biases (dividing by the group's spread, averaging within each answer, and a KL term whose gradient is the forward KL's), has switches for each, tested on CPU (`configs/unbiased.yaml`). On a T4 the three together at β = 0.04 were 5.1 pp worse than the published objective (48.4% ± 1.1 against 53.5% ± 0.6, p = 0.005, three seeds each; 41% less KL). With only β changed, to 0.0123, the value that keeps the KL pull's relative strength (`matched_beta`), they matched it (53.2% ± 0.8; 95% CI −2.0 to +1.3 pp, inside the rule's −2-point margin by 0.03) and were 4.8 pp better than at β = 0.04: the coefficient, not the corrections, had cost the accuracy. `base.yaml` now uses the corrected objective and `published.yaml` keeps GRPO as published. Roadmap step 4, the reward contract: `gated.yaml`, which pays correctness only inside the `Answer: <number>` contract, was inconclusive against `base.yaml` on a T4 (53.8% ± 1.7 against 53.2% ± 0.8; 95% CI −3.0 to +4.1 pp), so `base.yaml` keeps `correct_graded`; the loophole it closes was used by 1.2% of samples, with format compliance at 100%. Coarse rounding (TECH_DEBT A4) is not a problem: 0 one-decimal and at most 4 whole-number cases in 200. Roadmap step 5, production polish: at μ = 1 without dropout the update reuses its own forward pass for the old log-probabilities, which is exact (|ρ − 1| was 0 in all 360 updates of six T4 runs) and 15% faster per update on a T4; `grpo export` writes a trained run as a standard peft adapter or merged model, and the export of `matched_s1`, reloaded with transformers + peft alone, gives the trained model's answers exactly. A T4 does not repeat a run bit for bit (adapters about 5e-6 apart with the same seed), so GPU comparisons are made against that noise. This completes the roadmap of 2026-12-15. Why answers are still wrong (`grpo errors`, 2026-12-19): every wrong greedy answer of the three `base.yaml` runs (224 of 600) writes the right calculation on the right numbers and then computes it wrong. The errors are divisions, multiplications by 1.xx, and carries in three-term sums. Evaluating the model's own setup exactly would make all 224 right, so on this task the plateau is arithmetic, not financial reasoning (docs/RESULTS.md). Full list: [`docs/TECH_DEBT.md`](docs/TECH_DEBT.md). Lessons and falsified claims: [`docs/LESSONS.md`](docs/LESSONS.md).

---

## References

- Shao et al., 2024. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300 — introduces GRPO.
- DeepSeek-AI, 2025. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* arXiv:2501.12948
- Liu et al., 2025. *Understanding R1-Zero-Like Training: A Critical Perspective.* arXiv:2503.20783 — length and std normalisation biases.
- Yu et al., 2025. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.* arXiv:2503.14476 — dynamic sampling drops questions without a learning signal.
- Schulman et al., 2017. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347
- Schulman, 2020. *Approximating KL Divergence* (blog post) — the k3 estimator.
- Chen et al., 2021. *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374 — unbiased pass@k.
- Hu et al., 2021. *LoRA.* arXiv:2106.09685 · Dettmers et al., 2023. *QLoRA.* arXiv:2305.14314

## License

MIT — see [`LICENSE`](LICENSE).
