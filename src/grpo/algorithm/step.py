"""One GRPO update for one question (``grpo_step``) or for several (``grpo_batch_step``).

    1 rollouts      sample G answers from the current policy
    2 rewards       score each answer (the reward function is given)
    3 advantages    group-relative; skip the step if the group carries no signal
    4 mask          keep the answer tokens only
    5 log-probs     reference (adapter zeroed) and rollout ("old") policies
    6 update        mu inner epochs of loss -> backward -> clip -> optimizer step

The step knows nothing about the task: it receives the prompt ids, the sample
(passed through to the reward function) and the reward function. Task-level
telemetry is computed by the caller from the returned texts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from .advantages import ADVANTAGES
from .losses import LOSSES
from .rollout import (
    completion_mask,
    generate_group,
    generate_groups,
    per_token_logps,
    stopped,
    true_lengths,
)


@dataclass
class StepResult:
    loss: Optional[float]               # None when the group was degenerate (skipped)
    kl: float = 0.0
    clip_frac: float = 0.0
    ratio_dev: float = 0.0              # max |rho - 1| at the first inner epoch: exactly 0 at
                                        # mu=1 without dropout; > 0 means the identity broke
    grad_norm: Optional[float] = None   # pre-clipping gradient norm of the last inner epoch
    nonfinite: bool = False             # the loss or gradient was NaN/inf: no update was applied
    entropy: Optional[float] = None     # mean next-token entropy over answer tokens under the
                                        # rollout policy; None for skipped (unscored) groups
    texts: List[str] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    breakdown: List[Dict[str, float]] = field(default_factory=list)
    completion_lengths: List[int] = field(default_factory=list)
    truncated: List[bool] = field(default_factory=list)   # cut off at max_new_tokens

    @property
    def skipped(self) -> bool:
        """The group carried no signal (all rewards equal), so no update was attempted."""
        return self.loss is None and not self.nonfinite


def loss_settings(cfg) -> Dict[str, object]:
    """The loss's keyword arguments from the config (see ``losses.py``). The
    settings added in step 3 are passed only when set away from their defaults,
    so a loss registered with the older signature (``epsilon``, ``beta``) keeps
    working, and fails loudly if asked for a setting it cannot honour."""
    algo = cfg.algorithm
    out: Dict[str, object] = dict(epsilon=algo.epsilon, beta=algo.beta)
    if algo.loss_normalisation != "answer":
        out["normalisation"] = algo.loss_normalisation
        if algo.loss_normalisation == "constant":
            out["max_tokens"] = cfg.sampling.max_new_tokens
    if algo.kl_estimator != "k3":
        out["kl_estimator"] = algo.kl_estimator
    return out


DROPOUT_SETTINGS = ("attention_dropout", "hidden_dropout", "attn_pdrop", "resid_pdrop",
                    "embd_pdrop", "hidden_dropout_prob", "attention_probs_dropout_prob")


def one_pass(policy, cfg) -> bool:
    """True when the rollout policy IS the policy being updated, so its log-probs
    need no pass of their own: one inner epoch (mu = 1) and no dropout anywhere in
    the model. Then rho = exp(logp_new - logp_old) == 1 exactly, and one pass with
    grad gives logp_new, its detached copy as logp_old, and the entropy (as TRL's
    GRPO does with one iteration). With dropout or mu > 1 the separate no-grad pass
    is kept, since there logp_old differs from logp_new (``run6.yaml``, LoRA dropout
    0.05, keeps it). Read from the model itself, not the config, so a policy built
    any other way is judged by what it will actually compute."""
    if cfg.algorithm.mu != 1:
        return False
    model = policy.model
    if any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules()):
        return False
    model_cfg = getattr(model, "config", None)
    return not any(isinstance(getattr(model_cfg, k, None), (int, float))
                   and getattr(model_cfg, k) > 0 for k in DROPOUT_SETTINGS)


def grpo_step(policy, prompt_ids: torch.Tensor, sample: dict, reward, optimizer,
              cfg) -> StepResult:
    """``cfg`` is the full ``Config`` (algorithm, sampling and training sections)."""
    algo = cfg.algorithm
    advantage_fn = ADVANTAGES.get(algo.advantage)
    loss_fn = LOSSES.get(algo.loss)

    seqs, plen = generate_group(policy, prompt_ids, algo.group_size, cfg.sampling)    # 1
    stop_ids = policy.stop_token_ids()
    lengths = true_lengths(seqs, plen, stop_ids)
    texts = [policy.tokenizer.decode(seqs[i, plen:lengths[i]], skip_special_tokens=True)
             for i in range(algo.group_size)]

    totals, rows = reward.score_group(texts, sample)                                   # 2
    result = StepResult(loss=None, texts=texts, rewards=totals, breakdown=rows,
                        completion_lengths=[L - plen for L in lengths],
                        truncated=[not s for s in stopped(seqs, plen, stop_ids)])

    adv = advantage_fn(torch.tensor(totals, device=policy.device, dtype=torch.float32))  # 3
    if adv is None:
        return result                                                                   # skip

    mask = completion_mask(algo.group_size, seqs.shape[1], plen, lengths, policy.device)  # 4
    logp_ref = per_token_logps(policy, seqs, use_adapter=False)                         # 5
    single = one_pass(policy, cfg)
    if not single:
        logp_old, entropy = per_token_logps(policy, seqs, use_adapter=True, with_entropy=True)
        logp_old = logp_old.detach()
        result.entropy = float(entropy[mask > 0].mean()) if mask.any() else None

    policy.model.train()
    for epoch in range(algo.mu):                                                        # 6
        if single:
            logp_new, entropy = per_token_logps(policy, seqs, use_adapter=True,
                                                requires_grad=True, with_entropy=True)
            logp_old = logp_new.detach()
            result.entropy = float(entropy[mask > 0].mean()) if mask.any() else None
        else:
            logp_new = per_token_logps(policy, seqs, use_adapter=True, requires_grad=True)
        if epoch == 0:
            # Direct check of the rho == 1 identity; the clip fraction is only an
            # indirect symptom (small deviations never cross the +/-epsilon bound).
            with torch.no_grad():
                dev = (torch.exp(logp_new - logp_old) - 1.0).abs()
                result.ratio_dev = float(dev[mask > 0].max()) if mask.any() else 0.0
        loss, result.kl, result.clip_frac = loss_fn(logp_new, logp_old, logp_ref, adv, mask,
                                                    **loss_settings(cfg))
        optimizer.zero_grad()
        if not torch.isfinite(loss):
            return _nonfinite(result, optimizer)
        loss.backward()
        result.grad_norm = float(torch.nn.utils.clip_grad_norm_(
            policy.trainable_parameters(), cfg.training.grad_clip))
        if not torch.isfinite(torch.tensor(result.grad_norm)):
            return _nonfinite(result, optimizer)
        optimizer.step()
        result.loss = loss.item()
    return result


def _nonfinite(result: StepResult, optimizer) -> StepResult:
    """A NaN/inf loss or gradient: apply no update. One such step would otherwise
    write NaN into every adapter weight, and every later step and the saved adapter
    would be silently meaningless. The caller counts these and stops the run."""
    optimizer.zero_grad()
    result.loss, result.nonfinite = None, True
    return result


@dataclass
class BatchResult:
    """One update over several questions: each question's group (``groups``, with its
    texts, rewards and entropy; ``loss`` None when the group carried no signal) and the
    update's own numbers, averaged over the groups that took part."""
    groups: List[StepResult]
    loss: Optional[float] = None        # mean of the informative groups' losses
    kl: float = 0.0
    clip_frac: float = 0.0
    ratio_dev: float = 0.0
    grad_norm: Optional[float] = None
    nonfinite: bool = False
    informative: int = 0                # groups whose rewards differed (the others skipped)

    @property
    def skipped(self) -> bool:
        """No group carried a signal, so no update was attempted."""
        return self.loss is None and not self.nonfinite

    @property
    def texts(self) -> List[str]:
        return self.groups[0].texts


def grpo_batch_step(policy, prompts: List[torch.Tensor], samples: List[dict], reward,
                    optimizer, cfg) -> BatchResult:
    """One GRPO update over ``len(prompts)`` questions (``training.questions_per_step``).

    All answers are sampled in one call (``generate_groups``). Each question's group is
    scored and its advantages computed exactly as in ``grpo_step``; groups whose
    rewards are all equal carry no signal and are left out. The update's gradient is
    the MEAN of the informative groups' gradients (each group's loss is the original
    GRPO loss for that question), accumulated group by group so only one group's
    graph is in memory at a time; then one clip and one optimizer step per inner
    epoch. If any group's loss or the gradient is not finite, no update is applied.
    One question is ``grpo_step`` exactly.
    """
    if len(prompts) == 1:
        r = grpo_step(policy, prompts[0], samples[0], reward, optimizer, cfg)
        return BatchResult(groups=[r], loss=r.loss, kl=r.kl, clip_frac=r.clip_frac,
                           ratio_dev=r.ratio_dev, grad_norm=r.grad_norm, nonfinite=r.nonfinite,
                           informative=int(r.loss is not None))
    algo = cfg.algorithm
    advantage_fn = ADVANTAGES.get(algo.advantage)
    loss_fn = LOSSES.get(algo.loss)
    stop_ids = policy.stop_token_ids()
    out = BatchResult(groups=[])
    single = one_pass(policy, cfg)
    work = []                     # (group, seqs, mask, logp_ref, logp_old or None, adv)
    for (seqs, plen), sample in zip(generate_groups(policy, prompts, algo.group_size,
                                                    cfg.sampling), samples, strict=True):
        lengths = true_lengths(seqs, plen, stop_ids)
        texts = [policy.tokenizer.decode(seqs[i, plen:lengths[i]], skip_special_tokens=True)
                 for i in range(algo.group_size)]
        totals, rows = reward.score_group(texts, sample)
        g = StepResult(loss=None, texts=texts, rewards=totals, breakdown=rows,
                       completion_lengths=[L - plen for L in lengths],
                       truncated=[not s for s in stopped(seqs, plen, stop_ids)])
        out.groups.append(g)
        adv = advantage_fn(torch.tensor(totals, device=policy.device, dtype=torch.float32))
        if adv is None:
            continue
        mask = completion_mask(algo.group_size, seqs.shape[1], plen, lengths, policy.device)
        logp_ref = per_token_logps(policy, seqs, use_adapter=False)
        logp_old = None
        if not single:
            logp_old, entropy = per_token_logps(policy, seqs, use_adapter=True, with_entropy=True)
            g.entropy = float(entropy[mask > 0].mean()) if mask.any() else None
            logp_old = logp_old.detach()
        work.append((g, seqs, mask, logp_ref, logp_old, adv))
    out.informative = len(work)
    if not work:
        return out                                                          # skip

    policy.model.train()
    for epoch in range(algo.mu):
        optimizer.zero_grad()
        losses, kls, clips = [], [], []
        for g, seqs, mask, logp_ref, logp_old, adv in work:
            if single:
                logp_new, entropy = per_token_logps(policy, seqs, use_adapter=True,
                                                    requires_grad=True, with_entropy=True)
                logp_old = logp_new.detach()
                g.entropy = float(entropy[mask > 0].mean()) if mask.any() else None
            else:
                logp_new = per_token_logps(policy, seqs, use_adapter=True, requires_grad=True)
            if epoch == 0:
                with torch.no_grad():
                    dev = (torch.exp(logp_new - logp_old) - 1.0).abs()
                    out.ratio_dev = max(out.ratio_dev,
                                        float(dev[mask > 0].max()) if mask.any() else 0.0)
            loss, kl, clip = loss_fn(logp_new, logp_old, logp_ref, adv, mask,
                                     **loss_settings(cfg))
            if not torch.isfinite(loss):
                return _batch_nonfinite(out, optimizer)
            (loss / len(work)).backward()              # the mean of the groups' gradients
            losses.append(loss.item())
            kls.append(kl)
            clips.append(clip)
            g.loss = loss.item()
        out.grad_norm = float(torch.nn.utils.clip_grad_norm_(
            policy.trainable_parameters(), cfg.training.grad_clip))
        if not torch.isfinite(torch.tensor(out.grad_norm)):
            return _batch_nonfinite(out, optimizer)
        optimizer.step()
        out.loss = sum(losses) / len(losses)
        out.kl, out.clip_frac = sum(kls) / len(kls), sum(clips) / len(clips)
    return out


def _batch_nonfinite(out: BatchResult, optimizer) -> BatchResult:
    """All or nothing: one group's NaN/inf stops the whole update (see ``_nonfinite``)."""
    optimizer.zero_grad()
    out.loss, out.nonfinite = None, True
    for g in out.groups:
        g.loss = None
    return out
