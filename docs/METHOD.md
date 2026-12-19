# Method

## The objective

$$\mathcal{J}(\theta)=\mathbb{E}\Big[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t}\Big(\min\big(\rho_{i,t}\hat A_i,\ \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\big)-\beta\,\mathbb{D}_{KL}\Big)\Big]$$

## Equation → code

| term | meaning | implementation |
|---|---|---|
| $o_1..o_G$ | G completions of one question, sampled from $\pi_\theta$ itself (temperature 1, no top-p, top-k or repetition filter: on-policy) | `grpo.algorithm.rollout.generate_group` (one batched call; every decoding setting explicit, `decoding_kwargs`); `generate_groups` samples B questions' groups in one left-padded call |
| $r_i$ | reward for completion i | `grpo.rewards.CompositeReward.score_group` (built from `reward.components`) |
| $\hat A_i=(r_i-\bar r)/\sigma_r$ | group-relative advantage; `None` if σ≈0 | `grpo.algorithm.advantages.group_advantages` (registered as `group_std`); `group_mean` keeps $r_i-\bar r$ (below) |
| $\sum_t$ over completion tokens | score the model's own words only, positions `plen-1 .. L-2` | `grpo.algorithm.rollout.completion_mask`, `true_lengths` |
| $\pi_\theta$, $\pi_{ref}$ | policy and reference log-probs | `grpo.algorithm.rollout.per_token_logps(use_adapter=True/False)` |
| $\rho=\pi_\theta/\pi_{old}$ | importance ratio; exactly 1 at μ=1 without dropout | `grpo.algorithm.losses.grpo_loss` (registered as `grpo`) |
| $\mathbb{D}_{KL}\approx e^{\delta}-\delta-1$ | k3 estimator, δ = log π_ref − log π_θ, always ≥ 0; its gradient is the forward KL's (below) | `grpo.algorithm.losses.k3_kl`; `algorithm.kl_estimator: k2` uses `k2_kl_loss` for the gradient |
| $1/\lvert o_i\rvert$ | length normalisation | `grpo.algorithm.losses.grpo_loss` (`algorithm.loss_normalisation: answer`; `token` and `constant` below) |
| update | LoRA parameters only, gradient-norm clipped, AdamW | `grpo.algorithm.step.grpo_step` |
| $\mathbb{E}_q$ over questions | each update averages the gradients of B questions (`training.questions_per_step`); questions whose group has no learning signal are left out of the average | `grpo.algorithm.step.grpo_batch_step` (B = 1 is `grpo_step`) |

The refactor into these modules did not change the update: `tests/test_algorithm.py::test_update_matches_the_original_implementation` checks loss, KL, clip fraction and the updated weights against values recorded from the pre-refactor code (exact on the recording machine; within float32 noise on other CPUs).

## Why the group mean is enough

The policy-gradient theorem gives ∇J = E[(R − b)∇log π_θ] for any baseline b that does not depend on the sampled answer, because E[b∇log π_θ] = b∇Σπ_θ = b∇1 = 0. Subtracting b leaves the gradient unbiased and lowers its variance. PPO learns b with a value network. GRPO uses the mean reward of the G attempts at the same question — a Monte-Carlo estimate of exactly that quantity, for free.

**Cost:** a noisier baseline than a trained critic, and every token in a completion receives the same advantage.

**Several questions per update.** The objective is an expectation over questions as well as answers. With one question per update, each step's gradient estimates it from a single question, so the step's direction depends heavily on which question came up. With B questions (`training.questions_per_step`), the update is the mean of their per-question GRPO gradients; the mean of B independent estimates has 1/B of the variance of one. A question whose G answers all scored the same has no advantage (the estimator returns `None`, and with one question the step is skipped), so it is left out of the mean rather than counted as a zero that shrinks the step: the size of the step does not depend on how many questions happened to be too easy or too hard (DAPO's dynamic sampling also drops such questions, and samples new ones until the batch is full). Each update still uses fresh on-policy samples, so `training.steps` still counts updates, and each update sees B times as many questions.

## Three biases of the published objective, and the switches that remove them

Each is a setting in `algorithm`: on in `base.yaml` since 2026-12-18, off in `configs/published.yaml` (GRPO as published, the earlier `base.yaml`). `tests/test_objective.py` checks each against the property below.

**1. Dividing by the group's spread** (`advantage: group_mean`, Liu et al. 2025, "Dr. GRPO"). $(r_i-\bar r)/\sigma_r$ rescales every group to unit spread, so the size of a push no longer says how much better an answer was. In a group of six, one right answer (1.0) among five wrong ones (0) gets +2.04; one wrong answer that earned a 0.1 format bonus among five that did not also gets +2.04. With $r_i-\bar r$ they get +0.83 and +0.083. Mean-centring alone is the policy-gradient baseline of the previous section, so the update is the plain gradient of the expected reward; it also stops questions with a small spread (nearly always right, or nearly always wrong) from weighing as much as questions the model gets right half the time.

**2. Averaging within each answer** (`loss_normalisation`). With $1/\lvert o_i\rvert$ every answer weighs the same whatever its length, so each token of a long answer weighs less: a wrong answer of 8 tokens is pushed down a quarter as much per token as a wrong answer of 2 tokens, which favours long wrong answers (and short right ones). `token` (DAPO) divides the sum over the group's tokens by their number; `constant` (Dr. GRPO) divides by $G\cdot$`max_new_tokens`, the same in every group, which makes the update the policy gradient of $\sum_t(\hat A_i-\beta\,\mathrm{KL}_t)$ scaled by a constant. With AdamW the overall scale matters little; what changes is the relative weight of tokens, answers and questions.

**3. The KL term's gradient** (`kl_estimator: k2`). The k3 *value* $e^{\delta}-\delta-1$ is an unbiased estimate of $\mathrm{KL}(\pi_\theta\Vert\pi_{ref})$ at a token's state, but differentiating it gives $(1-\pi_{ref}/\pi_\theta)\nabla\log\pi_\theta$, whose expectation over on-policy tokens is $\nabla\mathrm{KL}(\pi_{ref}\Vert\pi_\theta)$: the forward KL, which pulls the policy back toward every token the reference would say. The objective names the reverse KL, which pushes it away from tokens the reference would not say. $w\,(\log\pi_\theta-\log\pi_{ref})^2/2$ with $w=\pi_\theta/\pi_{old}$ held constant has expected gradient $\nabla\mathrm{KL}(\pi_\theta\Vert\pi_{ref})$, on- and off-policy. The two differ most where the policy has moved far from the reference; on a five-token example the tests enumerate, they push one token in opposite directions. The logged KL is k3's value with either setting. Both are per-token KLs at the visited states: neither includes how changing the policy changes which states are visited.

With `group_mean`, $\beta$ is in reward units per nat of an answer's KL, as in the textbook objective $\mathbb{E}[r]-\beta\,\mathrm{KL}$; since advantages are no longer scaled up to unit spread, the KL pull at $\beta=0.04$ is relatively two to three times as strong as in the published objective. On a T4 the three corrections together at $\beta=0.04$ learned less (48.4% against 53.5% sampled strict accuracy, three seeds each) with 41% less KL, and were not adopted (docs/RESULTS.md); the matched β below separated the two. For one group with spread $s$, GRPO's loss at $\beta$ is exactly the mean-centred loss at $\beta(s+10^{-4})$ divided by $s+10^{-4}$, so $\beta(\bar s+10^{-4})$, with $\bar s$ the mean spread of the groups that carried a signal, gives mean-centred advantages the old relative KL strength on average (`grpo.algorithm.advantages.matched_beta`); at that $\beta$ (0.0123 from the published runs' logs) the corrected objective matched the published one on a T4 (53.2% ± 0.8 against 53.5% ± 0.6; 95% CI −2.0 to +1.3 pp) and was 4.8 pp better than at 0.04, so the coefficient, not the corrections, had cost the accuracy. `base.yaml` uses the corrected objective with $\beta=0.0123$.

**At μ = 1** (one update per group, as in DeepSeekMath and TRL's default), the rollout policy and the policy being updated are the same weights, so ρ = 1 and the clip never binds. The gradient is then $\hat A_i\nabla\log\pi_\theta$ plus the KL pull: REINFORCE with the group mean as baseline. The loss *value* is about β × KL (advantages average to zero), so it is not a progress metric. The same identity saves work: since $\pi_{old}$ is the policy being updated, the update takes the "old" log-probabilities from its own forward pass (detached) instead of a separate pass, as TRL does with one iteration (`grpo.algorithm.step.one_pass`). It is exact, not an approximation, wherever the separate pass gave the same numbers: runs log the largest |ρ − 1| of every update, which is 0 on the CPU, and `notebooks/polish_t4.ipynb` reads it from the earlier T4 runs and trains before and after the change on the T4. With μ > 1 or any dropout (`run6.yaml`), ρ ≠ 1 and the separate pass is kept.

## Reward

$$r=\begin{cases}1 & |p-a^*|\le\tau\\ \lambda\exp\!\big(-\tfrac{|p-a^*|}{\kappa\max(1,|a^*|)}\big)&\text{otherwise}\\ 0&\text{unparseable}\end{cases}\quad+\;0.1\cdot\mathbb{1}[\text{``Answer:''}]$$

- Depends only on relative error, so it is scale-free.
- **λ < 0.5**: two partial credits must never outrank one exact answer, or guessing becomes reward-optimal.
- **Affine invariance**: Â is unchanged by r → αr + β (α > 0). Only differences between answers to the same question matter, and a component that scores every group member identically contributes exactly zero gradient — once it has actually saturated.
- **Consequence of dividing by the group std:** in a group where every answer is wrong, tiny differences in partial credit (or the format bonus alone) are scaled up to full-size advantages. The 10:1 weighting holds only in groups that mix right and wrong answers. (Liu et al. 2025 call this a question-level difficulty bias.)

Reward components (`grpo.rewards.components`, selected in `reward.components`):

| component | correctness | note |
|---|---|---|
| `correct_binary` | pass/fail | parser fallback allowed |
| `correct_graded` | partial credit | parser fallback allowed (the Run 6 reward) |
| `correct_gated` | partial credit **only** for `Answer: <number>` | proposed fix; not yet validated |
| `format` | — | 1 if the strict parser reads an `Answer: <number>` (Run 6 and `strict_format: false`: the tag alone) |

A component counts an answer as correct when it lies within 0.5% of the label (`task.tolerance_mode: relative`; a small floor near zero, e.g. ±0.05 points for a percentage). The tolerance is shared by the reward and the evaluation metric. It absorbs rounding to two decimals but not arithmetic slips: Run 6's absolute rule (±$0.10, ±0.5 points; `run6.yaml`) accepted 99% of projections computed with a growth rate one point off. `tools/tolerance_study.py` prints the comparison.

The four reward "arms" of the original project are combinations of these: `binary` = correct_binary + 0.1·format, `graded` = correct_graded + 0.1·format, `graded_nofmt` = correct_graded, `graded_gated` = correct_gated + 0.1·format.

## Provenance

| component | label | note |
|---|---|---|
| group sampling, group-relative advantage | **GRPO** | the defining idea; the division by the group's spread is biased: `base.yaml` mean-centres (`advantage: group_mean`) since 2026-12-18; `published.yaml` divides |
| clipped surrogate | **GRPO** | inherited from PPO |
| KL to a frozen reference, k3 estimator | **GRPO** | as in DeepSeekMath; its gradient is the forward KL's (`base.yaml`: `kl_estimator: k2`, which follows the reverse KL; `published.yaml`: k3) |
| length-normalised token loss | **GRPO** | the original form; has a known length bias (`base.yaml`: `loss_normalisation: constant`; `published.yaml`: per answer) |
| sequence advantage on every token | **GRPO** | crude, unbiased |
| mean-centred advantages; every token weighted 1/(G·`max_new_tokens`) (`base.yaml`) | **Dr. GRPO** | Liu et al. 2025; removes the spread and length biases |
| importance-weighted k2 KL term; β matched to the published strength, 0.0123 (`base.yaml`) | ours | the gradient of the KL the objective names; β keeps the KL pull's relative strength (`matched_beta`) |
| LoRA on a frozen base (float32 since 2.1; Run 6: 4-bit) | simplification | restricted policy space; with 4-bit, quantisation noise (on a T4 it also changed 19 of 20 greedy answers and was slower) |
| reference by restoring pristine LoRA tensors | simplification | exact: LoRA B = 0 *is* the base model |
| 8 questions per update (`training.questions_per_step: 8` in `base.yaml`; `run6.yaml`: 1) | **GRPO** | a batch of questions per update, as in DeepSeekMath (which uses far larger batches); on a T4, 8 questions beat one at the same number of updates (docs/RESULTS.md) |
| gradient checkpointing off | simplification | required by adapter toggling |
| graded reward, λ bound, gated component | ours | |
| format reward at 10:1 | ours | anti-hacking constraint |
| one-shot prompt | ours | the reward could not fire without it |
| synthetic dataset | ours | four templates, 1–2 steps |

## Design decisions

- **Explicit adapter state.** `Policy` owns every transition — `snapshot`, `restore`, `reset`, `use_base` — instead of relying on a library context manager's lifetime.
- **Arm-independent telemetry.** Exact correctness is always the task's evaluation metric; partial credit is always measured at the fixed `evaluation.telemetry_lam`.
- **Paired schedule and paired evaluation.** Every run sees the same question sequence; before/after are compared question by question (McNemar) on held-out questions that do not repeat a training question. The verdict is on the sampled strict accuracy (the share of the policy's own samples that are correct and in the output format, compared question by question with a paired z-test), or on greedy strict accuracy for configs without samples; when several runs are compared, p-values are Holm-adjusted.
- **Fingerprinted caches.** A cached stage is reused only if every setting that can change its output is unchanged.
- **Direct ratio telemetry.** `max |ρ−1|` is logged at the first inner epoch; clip fraction is only an indirect symptom.
