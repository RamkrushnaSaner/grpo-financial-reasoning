# Experiment data

One summary file per experiment, exactly as the notebook of that experiment wrote it on Colab (paths under `/content/drive` are the run folders there). [`../RESULTS.md`](../RESULTS.md) reports them, and `tests/test_results.py` recomputes its headline figures from these files.

| file | experiment | contents |
|---|---|---|
| `phase0.json` | 1 | Run 6's reproduction, paired tests, sampling gap, speed |
| `precision.json` | 2 | speed, memory and drift of four weight precisions |
| `noise_floor.json`, `noise_floor_4bit.json` | 3 | three seeds, float32 and 4-bit |
| `batched_eval.json` | 4 | one question at a time against batches of 8 to 64 |
| `sampled_eval.json` | 5 | greedy and sampled scores of the untrained model and three seeds |
| `learning_curve.json` | 6 | 120 updates with a mini-test every 10 |
| `batched_training.json`, `batched_seeds.json` | 7 | 8 questions per update: seed 1, then three seeds against one question |
| `objective.json`, `objective_matched.json` | 8 | the corrected objective at β 0.04 and at 0.0123 |
| `reward.json` | 9 | the gated reward against the graded one |
| `polish.json` | 10 | update speed, run-to-run noise, export checks |
| `errors.json` | 11 | all 311 wrong greedy answers with their text |

The `code` field is the commit that ran (`noise_floor_4bit.json` has none: it ran 6a9141c).

Two names inside the files refer to the code of their time:

- In `objective.json` and `objective_matched.json`, `base` is the published objective, now `configs/published.yaml`. In `reward.json`, `base` is today's `configs/base.yaml`.
- The `cause` of each answer in `errors.json` comes from the first version of the classifier, which misread 74 of the 311. The reported counts come from `grpo.evaluation.errors` applied to the texts in the file.
