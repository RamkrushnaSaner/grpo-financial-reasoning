# GRPO from First Principles

[![tests](https://github.com/RamkrushnaSaner/grpo-financial-reasoning/actions/workflows/tests.yml/badge.svg)](https://github.com/RamkrushnaSaner/grpo-financial-reasoning/actions/workflows/tests.yml) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![pytorch](https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c) ![license](https://img.shields.io/badge/license-MIT-green)

A tested, modular PyTorch implementation of Group Relative Policy Optimization (GRPO), the reinforcement-learning algorithm behind DeepSeekMath and DeepSeek-R1. It fine-tunes Qwen2.5-0.5B-Instruct with LoRA to answer short financial questions whose answers can be checked by a program.

The algorithm is written out rather than imported from an RL library: rollouts, rewards, advantages, the clipped loss, the KL penalty and the update. One training run takes about 27 minutes on a free Colab T4.

## Results

60 updates, three training seeds, 200 held-out questions (`configs/base.yaml`, mean ± sd across seeds):

| metric | untrained | after GRPO | change |
|---|---|---|---|
| **Sampled strict accuracy** (8 samples per question) | 23.2% | **53.2 ± 0.8%** | **+30.0 pp** |
| Greedy strict accuracy (single best answer) | 56.5% | 62.7 ± 2.5% | +6.2 pp |
| Format compliance | 97.0% | 100% | +3.0 pp |

*Strict* means the number is right **and** written as `Answer: <number>`.

- **GRPO made the model consistent more than it made it smarter.** Its samples are right more than twice as often, while its best guess improved by about 6 points.
- **What helped:** averaging each update over 8 questions instead of one (+7.1 pp, p = 0.018) and full-precision weights (4-bit cost the untrained model 28 points of greedy accuracy).
- **What did not:** removing three known biases of the GRPO loss matched the published loss but did not beat it, and a stricter reward was inconclusive.
- **What is left is arithmetic.** All 224 wrong greedy answers of the trained models set up the right calculation and then compute it wrong.

**Limits.** The questions are synthetic, from four templates, and held out by question, not by template: this is not evidence of general financial reasoning. The study covers one 0.5B model and three seeds per configuration.

Every experiment, its decision rule and its data: [`docs/RESULTS.md`](docs/RESULTS.md).

## Quickstart

**CPU, no model download** (tests, math checks, and the whole pipeline on a tiny stand-in model):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
make test
make validate
make check
```

**GPU** (a Colab T4 is enough; [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb) does this step by step):

```bash
pip install -e ".[train,dev]"
make smoke       # a few minutes: every stage on the real model
make base        # the current method, configs/base.yaml
```

**Ask the untrained and the trained model the same question:**

```bash
grpo ask configs/base.yaml --samples 6 \
  --context "Current annual revenue is \$4.8B with a 6% annual growth rate." \
  --question "What is the projected revenue in \$B for next year?" \
  --answer 5.09 --answer-type dollar
```

## How it works

```
8 questions ──> 6 sampled answers each (temperature 1, no filters)
            ──> reward   = correctness (partial credit up to 0.3) + 0.1 · format
            ──> advantage = reward − mean reward of the question's 6 answers
                            (a question whose answers all score the same is skipped)
            ──> loss     = −(clipped advantage term − β · KL to the untrained model)
            ──> one AdamW step on the LoRA weights, averaged over the questions
```

The mean reward of the group replaces the value network that PPO would have to train. `configs/base.yaml` uses a corrected form of the loss; `configs/published.yaml` keeps GRPO as published. [`docs/METHOD.md`](docs/METHOD.md) maps every term of the equation to its function and explains the difference.

## Configurations

`configs/base.yaml` documents every setting. The others extend it and list only what differs.

| config | purpose |
|---|---|
| `base.yaml` | the current method; start new experiments here |
| `published.yaml` | GRPO's loss as published |
| `unbiased.yaml` | the corrected loss at the published β; worse, kept as the reference for β matching |
| `gated.yaml` | correctness pays only inside the `Answer: <number>` format; inconclusive |
| `run6.yaml` | the first reported run with its known flaws, for reproduction |
| `smoke.yaml`, `cpu_smoke.yaml` | quick checks of every stage on a GPU or a CPU |
| `ablations/*.yaml` | binary reward, no format reward, λ above its safe bound |

Override any setting on the command line: `grpo run configs/base.yaml --set algorithm.mu=2 --set experiment.name=mu2`.

## Commands

```bash
grpo run CONFIG                       # train, evaluate and report one configuration
grpo sweep CONFIG ... --seeds 1 2 3   # several configurations, each under several seeds
grpo summarize RUN_DIR ...            # compare finished runs
grpo evaluate CONFIG [--run-dir DIR]  # score the untrained model or a saved adapter
grpo errors RUN_DIR ...               # sort every wrong answer by cause
grpo export RUN_DIR [--merged]        # write a standard peft adapter or a merged model
grpo ask CONFIG --question ...        # one question, before and after training
grpo config CONFIG                    # print the resolved settings
grpo validate                         # check the reward and the GRPO math on a CPU
grpo diagnose CONFIG                  # model, sampling and speed on this GPU
grpo precision CONFIG                 # which weight precision suits this GPU
```

A run writes its settings, library versions, metrics, per-question answers and report to `results/<name>/`. Finished stages are cached by the settings that affect them, and interrupted runs resume from a checkpoint.

An exported adapter needs nothing from this project:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                            revision="7ae557604adf67be50417f59c2c2f167def9a775")
model = PeftModel.from_pretrained(base, "results/base/export/adapter")
```

## Repository layout

```
configs/      YAML configurations
src/grpo/     the package: data, rewards, algorithm, model, training, evaluation, CLI
tests/        CPU test suite, including end-to-end runs on a tiny model
tools/        mutation testing, training-equivalence and export checks, tolerance study
notebooks/    Colab quickstart, the experiment notebooks, the archived original
docs/         method, architecture, results with their data, lessons, known gaps
```

| document | content |
|---|---|
| [`docs/RESULTS.md`](docs/RESULTS.md) | every experiment, with the data in [`docs/data/`](docs/data/) |
| [`docs/METHOD.md`](docs/METHOD.md) | the objective, term by term, and the design decisions |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | module map, interfaces, caching, how to extend |
| [`docs/LESSONS.md`](docs/LESSONS.md) | silent bugs found and claims the experiments refuted |
| [`docs/TECH_DEBT.md`](docs/TECH_DEBT.md) | known gaps |
| [`notebooks/README.md`](notebooks/README.md) | what each notebook does |

## Testing

`make test` runs on a CPU without downloading a model; a tiny stand-in drives the real training loop, evaluation and CLI. With `transformers` and `peft` installed, an integration test also runs the Hugging Face path on a small locally built Qwen2. CI runs both.

The suite is itself tested: `make mutation` puts known bugs back into a copy of the code, one at a time, and requires the tests to fail for each. The reported figures are tested too: `tests/test_results.py` recomputes them from `docs/data/`.

## References

- Shao et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* [arXiv:2402.03300](https://arxiv.org/abs/2402.03300). Introduces GRPO.
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.* [arXiv:2501.12948](https://arxiv.org/abs/2501.12948)
- Liu et al. (2025). *Understanding R1-Zero-Like Training: A Critical Perspective.* [arXiv:2503.20783](https://arxiv.org/abs/2503.20783). The length and spread biases (Dr. GRPO).
- Yu et al. (2025). *DAPO: An Open-Source LLM Reinforcement Learning System at Scale.* [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Schulman (2020). [*Approximating KL Divergence*](http://joschu.net/blog/kl-approx.html). The k3 estimator.
- Tang & Munos (2025). *On a Few Pitfalls in KL Divergence Gradient Estimation for RL.* [arXiv:2506.09477](https://arxiv.org/abs/2506.09477). The KL term's gradient.
- Chen et al. (2021). *Evaluating Large Language Models Trained on Code.* [arXiv:2107.03374](https://arxiv.org/abs/2107.03374). Unbiased pass@k.
- Hu et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

## License

[MIT](LICENSE)
