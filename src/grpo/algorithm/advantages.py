"""Advantage estimators: turn a group's rewards into per-answer advantages.

An estimator takes the G rewards for one question and returns G advantages,
or ``None`` when the group carries no learning signal (the step is skipped).
Register a variant with ``@ADVANTAGES.register("name")`` and select it with
``algorithm.advantage``.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Union

import torch

from ..registry import Registry

ADVANTAGES: Registry = Registry("advantage estimator")


@ADVANTAGES.register("group_std")
def group_advantages(rewards: Union[torch.Tensor, Sequence[float]],
                     eps: float = 1e-4) -> Optional[torch.Tensor]:
    """GRPO's estimator: A_i = (r_i - mean) / std, within one question's group.

    The group mean is a Monte-Carlo estimate of the policy's expected reward on
    this question: a baseline that costs nothing, which is why GRPO needs no
    critic. The mean includes the answer's own reward, so centring alone gives
    (G - 1)/G times the expected gradient (tests/test_objective.py). Returns None
    for a degenerate group (zero spread), which carries no information. ``std`` is
    the unbiased (N-1) estimate.

    Known property (Liu et al. 2025, "Dr. GRPO"): dividing by the group std
    gives a group whose rewards differ only slightly the same update size as
    a group with right and wrong answers.
    """
    r = rewards if torch.is_tensor(rewards) else torch.tensor(rewards, dtype=torch.float32)
    s = r.std()
    if s < 1e-6:
        return None
    return (r - r.mean()) / (s + eps)


@ADVANTAGES.register("group_mean")
def group_mean_advantages(rewards: Union[torch.Tensor, Sequence[float]]
                          ) -> Optional[torch.Tensor]:
    """Mean-centring only (Liu et al. 2025, "Dr. GRPO"): A_i = r_i - mean.

    The advantage stays in reward units, so it is the plain policy gradient of
    the expected reward with the group mean as baseline. A difference of 0.1 in
    reward moves the policy a tenth as much as a difference of 1, whereas
    ``group_std`` scales every group to unit spread: in a group of six, one
    answer worth 1.0 among five worth 0 and one worth 0.1 among five worth 0
    both get +2.04 under ``group_std``, and +0.83 and +0.083 here. Returns None
    for a degenerate group (no spread), as ``group_std`` does, so the same
    groups carry a learning signal.
    """
    r = rewards if torch.is_tensor(rewards) else torch.tensor(rewards, dtype=torch.float32)
    if r.std() < 1e-6:
        return None
    return r - r.mean()


def matched_beta(beta: float, records, group_size: int, eps: float = 1e-4) -> Dict[str, float]:
    """The KL coefficient that gives ``group_mean`` advantages the KL strength that
    ``group_std`` advantages had at ``beta``, from a run's metrics.jsonl records.

    For one group with reward spread s (the unbiased sd, as ``group_std`` uses), the
    ``group_std`` advantages are the ``group_mean`` ones divided by (s + eps), so the
    GRPO loss at ``beta`` is exactly the ``group_mean`` loss at ``beta * (s + eps)``,
    divided by (s + eps) (tests/test_objective.py). Relative to the push from the
    rewards, the KL pull was therefore ``beta * (s + eps)`` in reward units. One
    coefficient matches it on average: ``beta * (mean s + eps)``, the mean taken over
    the groups that carried a learning signal.

    ``records`` are metrics.jsonl rows: ``reward_std`` is the mean over the step's B
    groups of each group's population sd (0 for a group without signal), and
    ``informative`` the number of groups with signal (absent when B = 1).
    Returns ``beta``, the mean spread and the number of groups it pools.
    """
    total, groups = 0.0, 0
    for r in records:
        b = len(r["question"]) if isinstance(r.get("question"), list) else 1
        k = r["informative"] if "informative" in r else int(r["reward_std"] > 1e-9)
        total += float(r["reward_std"]) * b
        groups += int(k)
    if groups == 0:
        raise ValueError("no group with a learning signal in these records")
    spread = total / groups * math.sqrt(group_size / (group_size - 1))   # population -> unbiased
    return dict(beta=beta * (spread + eps), spread=spread, groups=groups)
