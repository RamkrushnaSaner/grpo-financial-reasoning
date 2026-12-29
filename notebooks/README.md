# Notebooks

| notebook | purpose |
|---|---|
| [`quickstart_colab.ipynb`](quickstart_colab.ipynb) | Start here: install, tests, a GPU smoke run, a full run and its report, one question before and after training |
| [`experiments/`](experiments/) | One notebook per experiment in [`docs/RESULTS.md`](../docs/RESULTS.md) |
| [`archive/grpo_master.ipynb`](archive/grpo_master.ipynb) | The original teaching notebook, whose code produced Run 6 (outputs not saved) |

## Experiments

Listed in the order they ran. Times are for a Colab T4.

| notebook | question | time |
|---|---|---|
| `phase0_t4_diagnostics` | Does the package reproduce Run 6, and what did Run 6 get wrong? | 2 h |
| `precision_t4` | Which weight precision is fastest and faithful? | 25 min |
| `noise_floor_t4` | How much do results vary with the training seed? | 1.5 h |
| `batched_eval_t4` | Does batched evaluation change any answer? | 30 min |
| `sampled_eval_t4` | Do sampled answers show training more clearly than greedy ones? | 20 min |
| `learning_curve_t4` | When does the gain come, and does it continue after 60 updates? | 45 min |
| `batched_training_t4` | Are 8 questions per update better than one? (seed 1) | 50 min |
| `batched_seeds_t4` | The same with three seeds, and the decision | 70 min |
| `objective_t4` | Does removing the loss's three biases cost accuracy? | 1 h 45 min |
| `objective_matched_t4` | The same with β matched to the old KL strength | 1 h 45 min |
| `reward_t4` | Does paying only for the required format help? | 1 h 45 min |
| `polish_t4` | Is the faster update exact, and does the export reproduce the model? | 45 min |
| `errors_cpu` | Why are the remaining answers wrong? (no GPU needed) | 4 min |

- **Resumable.** Progress is saved to Google Drive. After a disconnect, *Runtime → Run all* skips finished stages and continues the interrupted one.
- **Rehearsal.** `DRY_RUN = True` runs a notebook on small stand-ins in a few minutes; its numbers mean nothing.
- **Reproducing an old result.** A notebook checks out `main` unless told otherwise, and `configs/base.yaml` has changed since the earlier experiments. Set `GIT_REF` to the `code` commit recorded in the experiment's file in [`docs/data/`](../docs/data/) to run it as it was. Most notebooks from `sampled_eval_t4` on also compare against run folders that earlier ones left on Drive.

The archived notebook is history. Some of its statements were later corrected ([`docs/LESSONS.md`](../docs/LESSONS.md)): it blames the lower baseline on truncation, calls clipping exactly inert at one update per group (it used LoRA dropout, so it was not), and tests changes with the standard error of a single proportion.
