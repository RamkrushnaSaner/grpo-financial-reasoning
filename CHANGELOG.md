# Changelog

The results behind each decision are in [`docs/RESULTS.md`](docs/RESULTS.md).

## 2.1.0 (2026-12-29)

### Method (`configs/base.yaml`)

- **Eight questions per update** instead of one (`training.questions_per_step`): +7.1 pp sampled strict accuracy, p = 0.018.
- **Corrected GRPO objective**: mean-centred advantages (`advantage: group_mean`), equal token weights (`loss_normalisation: constant`), and a KL term with the gradient of KL(π ‖ ref) (`kl_estimator: k2`), with β rescaled from 0.04 to 0.0123. It matched the published objective, which stays available as `configs/published.yaml`.
- **Full-precision weights** (float32, pinned model commit) instead of 4-bit.
- **On-policy sampling**: every decoding setting is passed explicitly. Before, Qwen's own top-k and repetition penalty were filled in silently.
- **LoRA dropout 0**, so the importance ratio is exactly 1 at one update per batch.
- `configs/gated.yaml` (reward only inside the `Answer: <number>` format) was tested and not adopted.

### Evaluation

- **Sampled strict accuracy** (8 samples on each of 200 held-out questions) is the primary metric. Strict means correct and in the required format; lenient accuracy is still reported.
- Held-out questions that repeat a training question are skipped, and answers must be within 0.5% of the label instead of a fixed amount.
- The number parser reads thousands separators, Unicode minus signs and "-$".
- Evaluation has its own seed and decoding settings, and answers in batches (13.6 to 5.7 minutes with identical greedy answers).
- `grpo sweep --seeds` reports the spread across seeds; summaries give Holm-adjusted p-values; `grpo.stats.welch_test` compares configurations.

### Added

- Commands: `grpo evaluate`, `grpo errors`, `grpo export`, `grpo diagnose`, `grpo precision`.
- Training and evaluation resume after an interruption, bit for bit on a CPU.
- A progress chart during training (`evaluation.curve_every`), and logs of truncation, entropy and groups without a correct answer.
- `tools/same_training.py` (does a code change alter training?) and `tools/check_export.py` (does an export work without this project?).
- The summary data of every experiment in `docs/data/`, and `tests/test_results.py`, which recomputes the reported figures from it.

### Fixed

- A NaN or infinite loss skips the update instead of corrupting the adapter.
- The check that the reference differs from the trained policy ran with dropout on, which could hide a broken reference.
- Base-model evaluations are cached per weight precision, and sweeps reload the model for each seed.
- The model commit is recorded with transformers 5.

### Changed

- About 15% less time per update: one forward pass fewer, with identical results on a CPU.
- Experiment notebooks moved to `notebooks/experiments/`.

### Removed

- `docs/LEARNING_NOTES.md`: personal study notes with superseded figures.
- `requirements.txt`: it only repeated `pip install -e ".[train,dev]"`.

## 2.0.0 (2026-10-28)

- Split into modules with registries for tasks, rewards, advantage estimators, losses and model loaders, one `grpo` command, and nested YAML configs. The update itself is unchanged (`test_update_matches_the_original_implementation`).
- A tiny CPU stand-in model runs the whole pipeline in seconds.
- Dataset version 2: growth and margin labels are computed from the numbers the question shows. Version 1 is kept for Run 6.
- Before/after comparisons are paired (exact McNemar, paired bootstrap) and use saved per-question records.
- Caches are keyed by every setting that affects a stage, not by run name.

## 1.x

- **1.1.0:** the notebook became a package with a command line, configs and tests.
- **1.0.0:** the master notebook that produced Run 6 (`notebooks/archive/grpo_master.ipynb`).
