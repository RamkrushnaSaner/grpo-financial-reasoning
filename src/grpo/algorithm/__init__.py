"""The GRPO algorithm: advantage estimators, losses, rollout primitives and the
update step. Nothing here knows about the task or the reward design."""
from .advantages import ADVANTAGES, group_advantages
from .losses import LOSSES, grpo_loss, k3_kl
from .rollout import (
    build_prompt_ids,
    completion_mask,
    decoding_kwargs,
    generate_group,
    generate_groups,
    left_pad,
    per_token_logps,
    stopped,
    true_lengths,
)
from .step import BatchResult, StepResult, grpo_batch_step, grpo_step

__all__ = ["ADVANTAGES", "LOSSES", "BatchResult", "StepResult", "build_prompt_ids",
           "completion_mask", "decoding_kwargs", "generate_group", "generate_groups",
           "group_advantages", "grpo_batch_step", "grpo_loss", "grpo_step", "k3_kl",
           "left_pad", "per_token_logps", "stopped", "true_lengths"]
