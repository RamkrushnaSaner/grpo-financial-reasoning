"""Policy losses. A loss maps per-token log-probabilities and per-answer
advantages to a scalar to minimise.

Signature every registered loss must accept:

    loss_fn(logp_new, logp_old, logp_ref, adv, mask, *, epsilon, beta,
            normalisation, kl_estimator, max_tokens)
        -> (loss tensor, mean KL (float), clip fraction (float))

    logp_*  [G, T-1]  log p(token t+1 | tokens <= t) under the current policy
                      (with grad), the rollout policy, and the frozen reference
    adv     [G]       one advantage per answer
    mask    [G, T-1]  1 on the answer's tokens, 0 on prompt and padding
    normalisation     how token terms are averaged (``NORMALISATIONS``)
    kl_estimator      whose gradient the KL term follows (``KL_ESTIMATORS``)
    max_tokens        the generation budget, for ``normalisation="constant"``

The last three are passed only when set away from their defaults ("answer", "k3"),
so a loss that takes only ``epsilon`` and ``beta`` works with the default settings.

Register a variant with ``@LOSSES.register("name")``; select it with
``algorithm.loss``.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..registry import Registry

LOSSES: Registry = Registry("loss")


NORMALISATIONS = ("answer", "token", "constant")
KL_ESTIMATORS = ("k3", "k2")


def k3_kl(logp_ref: torch.Tensor, logp_new: torch.Tensor) -> torch.Tensor:
    """Per-token KL estimate e^d - d - 1 with d = logp_ref - logp_new (Schulman's
    k3). Unlike the naive -d it is always >= 0: a negative KL estimate would
    reward drifting away from the reference. Its *value* is an unbiased estimate
    of KL(pi || ref) at the token's state; its *gradient* is not that KL's: on
    on-policy samples, E[grad k3] = grad KL(ref || pi), the forward KL, which
    pulls the policy back toward every token the reference would say rather than
    away from tokens the reference would not (tests/test_objective.py)."""
    delta = logp_ref - logp_new
    return torch.exp(delta) - delta - 1.0


def k2_kl_loss(logp_ref: torch.Tensor, logp_new: torch.Tensor,
               logp_old: torch.Tensor) -> torch.Tensor:
    """Per-token KL term whose gradient is that of KL(pi || ref): w * d^2 / 2 with
    d = logp_new - logp_ref and w = pi/pi_old held constant. On tokens sampled
    from pi_old, E[grad] = E_old[w d grad log pi] = sum_y pi d grad log pi =
    grad KL(pi || ref) at that state. At mu = 1, w == 1. Its value is not a KL
    estimate (k3's is): use it only in the loss."""
    d = logp_new - logp_ref
    w = torch.exp(logp_new - logp_old).detach()
    return 0.5 * w * d * d


@LOSSES.register("grpo")
def grpo_loss(logp_new: torch.Tensor, logp_old: torch.Tensor, logp_ref: torch.Tensor,
              adv: torch.Tensor, mask: torch.Tensor, epsilon: float = 0.2,
              beta: float = 0.04, normalisation: str = "answer", kl_estimator: str = "k3",
              max_tokens: Optional[int] = None) -> Tuple[torch.Tensor, float, float]:
    """The GRPO objective (DeepSeekMath), negated for minimisation:

        J = mean_i [ 1/|o_i| sum_t ( min(rho*A_i, clip(rho, 1-eps, 1+eps)*A_i) - beta*KL ) ]

    with rho = exp(logp_new - logp_old). At mu = 1 and no dropout, rho == 1
    exactly, the clip never binds, and the gradient is A_i * grad log pi plus
    the KL pull.

    ``normalisation`` decides the weight of each token's term:
      - ``"answer"`` (GRPO): 1/|o_i| within an answer, then the mean over answers.
        Every answer weighs the same however long it is, so a long answer's tokens
        weigh less: a long wrong answer is pushed down less per token than a short
        one (the length bias of Liu et al. 2025).
      - ``"token"`` (DAPO): the sum over all the group's tokens / their number.
        Every token of the group weighs the same.
      - ``"constant"`` (Dr. GRPO): the sum over all tokens / (G * max_tokens).
        Every token weighs the same in every group, so the gradient is the plain
        policy gradient of sum_t (A_i - beta*KL_t), scaled by a constant.

    ``kl_estimator`` decides the KL term's gradient (its logged value is always
    k3's, an unbiased estimate of KL(pi || ref) per token):
      - ``"k3"`` (GRPO): the forward KL(ref || pi)'s gradient (see ``k3_kl``).
      - ``"k2"``: the gradient of KL(pi || ref), the KL the objective names
        (see ``k2_kl_loss``).
    """
    if normalisation not in NORMALISATIONS:
        raise ValueError(f"normalisation must be one of {NORMALISATIONS}, not {normalisation!r}")
    if kl_estimator not in KL_ESTIMATORS:
        raise ValueError(f"kl_estimator must be one of {KL_ESTIMATORS}, not {kl_estimator!r}")
    ratio = torch.exp(logp_new - logp_old)
    s1 = ratio * adv.unsqueeze(1)
    s2 = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * adv.unsqueeze(1)
    kl = k3_kl(logp_ref, logp_new)
    kl_term = kl if kl_estimator == "k3" else k2_kl_loss(logp_ref, logp_new, logp_old)
    per_token = (torch.min(s1, s2) - beta * kl_term) * mask
    if normalisation == "answer":
        per_resp = per_token.sum(1) / mask.sum(1).clamp(min=1)     # length-normalise
        loss = -per_resp.mean()                                        # ascend J
    elif normalisation == "token":
        loss = -per_token.sum() / mask.sum().clamp(min=1)
    else:
        if not max_tokens or max_tokens < 1:
            raise ValueError("normalisation 'constant' needs max_tokens >= 1")
        loss = -per_token.sum() / (mask.shape[0] * max_tokens)
    with torch.no_grad():
        denom = mask.sum().clamp(min=1)
        clip_frac = (((s2 < s1) & (mask > 0)).float().sum() / denom).item()
        kl_val = ((kl * mask).sum() / denom).item()
    return loss, kl_val, clip_frac
