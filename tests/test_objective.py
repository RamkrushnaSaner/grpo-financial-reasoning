"""The three switches that remove known biases from the GRPO objective, each
checked against the property it is meant to have.

- ``algorithm.advantage: group_mean``: advantages in reward units (Dr. GRPO).
- ``algorithm.loss_normalisation``: how much each token's term weighs.
- ``algorithm.kl_estimator``: whose gradient the KL term follows. Checked exactly,
  by enumerating every token of a small categorical policy, not by sampling.

The defaults reproduce the original objective exactly
(``test_update_matches_the_original_implementation`` in test_algorithm.py).
"""
import itertools

import pytest
import torch
from conftest import SAMPLE, tiny_config

from grpo.algorithm import ADVANTAGES, LOSSES, build_prompt_ids, grpo_loss, grpo_step
from grpo.algorithm.step import loss_settings
from grpo.config import ConfigError
from grpo.data import FinancialTask
from grpo.rewards import CompositeReward, RewardComponent
from grpo.testing import tiny_policy
from grpo.training import training_fingerprint

group_std, group_mean = ADVANTAGES.get("group_std"), ADVANTAGES.get("group_mean")


# ---------------------------------------------------------------- advantages

def test_group_mean_keeps_advantages_in_reward_units():
    right = [1.0, 0, 0, 0, 0, 0]          # one right answer among five wrong
    near_miss = [0.1, 0, 0, 0, 0, 0]      # all wrong; one earned a 0.1 bonus
    # group_std scales both groups to unit spread: the same push for both
    assert group_std(right)[0] == pytest.approx(2.04, abs=0.01)
    assert group_std(near_miss)[0] == pytest.approx(2.04, abs=0.01)
    # group_mean keeps the size of the difference
    assert group_mean(right)[0] == pytest.approx(5 / 6)
    assert group_mean(near_miss)[0] == pytest.approx(0.5 / 6)
    assert group_mean(right).sum() == pytest.approx(0.0, abs=1e-6)
    # doubling every reward doubles the advantage (group_std would not change)
    r = torch.tensor([0.9, 0.2, 0.0, 0.4, 1.0, 0.1])
    assert torch.allclose(group_mean(2 * r), 2 * group_mean(r))


def test_group_mean_follows_the_expected_reward_gradient():
    """Exact, over every group of G = 3 answers from a four-answer policy: the mean
    includes the answer's own reward, which scales the gradient by (G - 1)/G."""
    G, reward = 3, torch.tensor([1.0, 0.0, 0.3, 0.1], dtype=torch.float64)
    pi = torch.softmax(torch.tensor([0.2, -0.5, 1.0, 0.1], dtype=torch.float64), 0)
    grad_log = torch.eye(4, dtype=torch.float64) - pi       # d log pi(o) / d logits, by row
    expected = torch.zeros(4, dtype=torch.float64)
    for group in itertools.product(range(4), repeat=G):
        o = torch.tensor(group)
        adv = group_mean(reward[o])
        if adv is not None:
            expected += pi[o].prod() * (adv[:, None] * grad_log[o]).mean(0)
    assert torch.allclose(expected, (G - 1) / G * (pi * reward) @ grad_log)


def test_group_mean_skips_exactly_the_groups_group_std_skips():
    assert group_mean([0.5] * 6) is None and group_std([0.5] * 6) is None
    assert group_mean([0.5, 0.5, 0.5, 0.5, 0.5, 0.6]) is not None


# ---------------------------------------------------------------- normalisation

def _token_grads(normalisation, adv, lengths, max_tokens=10):
    """d loss / d logp_new for every answer token, at rho = 1 and beta = 0."""
    G, T = len(lengths), max(lengths) + 2
    mask = torch.zeros(G, T)
    for i, n in enumerate(lengths):
        mask[i, 1:1 + n] = 1                  # answer tokens after a prompt token
    logp = torch.full((G, T), -1.0, requires_grad=True)
    loss, _, _ = grpo_loss(logp, logp.detach(), logp.detach(), torch.tensor(adv), mask,
                           beta=0.0, normalisation=normalisation, max_tokens=max_tokens)
    loss.backward()
    return [logp.grad[i, 1].item() for i in range(G)], logp.grad, mask


def test_answer_normalisation_pushes_long_answers_less_per_token():
    # two wrong answers with the same advantage: 2 tokens and 8 tokens
    per_token, _, _ = _token_grads("answer", [-1.0, -1.0], [2, 8])
    # minimising the loss lowers each token's log-prob by -grad; per answer 1/|o_i|
    assert per_token[0] == pytest.approx(1.0 / (2 * 2))
    assert per_token[1] == pytest.approx(1.0 / (2 * 8))      # 4x less per token


@pytest.mark.parametrize("normalisation, weight", [("token", 1 / 10), ("constant", 1 / (2 * 10))])
def test_token_and_constant_normalisation_weigh_every_token_alike(normalisation, weight):
    per_token, grad, mask = _token_grads(normalisation, [-1.0, -1.0], [2, 8], max_tokens=10)
    assert per_token[0] == pytest.approx(per_token[1]) == pytest.approx(weight)
    assert torch.all(grad[mask == 0] == 0)                   # prompt and padding untouched


def test_constant_normalisation_is_the_same_in_every_group():
    short, _, _ = _token_grads("constant", [-1.0, 1.0], [1, 1], max_tokens=10)
    long, _, _ = _token_grads("constant", [-1.0, 1.0], [9, 9], max_tokens=10)
    assert short == pytest.approx(long)                      # "token" would differ 9x
    tok_short, _, _ = _token_grads("token", [-1.0, 1.0], [1, 1])
    tok_long, _, _ = _token_grads("token", [-1.0, 1.0], [9, 9])
    assert tok_short[0] == pytest.approx(9 * tok_long[0])


def test_constant_normalisation_needs_the_generation_budget():
    logp = torch.zeros(1, 3)
    with pytest.raises(ValueError, match="max_tokens"):
        grpo_loss(logp, logp, logp, torch.ones(1), torch.ones(1, 3), normalisation="constant")
    with pytest.raises(ValueError, match="normalisation"):
        grpo_loss(logp, logp, logp, torch.ones(1), torch.ones(1, 3), normalisation="mean")


# ---------------------------------------------------------------- KL gradient

TARGET = torch.tensor([2.0, 0.5, -1.0, 0.0, -2.5])        # reference logits
START = torch.tensor([-1.0, 1.5, 0.5, -0.5, 1.0])         # policy logits, far from it


def _expected_kl_gradient(kl_estimator, sample_logits=None):
    """E_{y ~ sampler}[grad of the loss's KL term at token y], computed exactly
    by enumerating the vocabulary. ``sample_logits`` = the rollout policy
    (mu > 1); None = on-policy."""
    theta = START.clone().requires_grad_(True)
    logp_pi = torch.log_softmax(theta, 0)
    logp_ref = torch.log_softmax(TARGET, 0)
    logp_old = (logp_pi.detach() if sample_logits is None
                else torch.log_softmax(sample_logits, 0))
    total = 0.0
    for y in range(len(TARGET)):
        new, old, ref = logp_pi[y].view(1, 1), logp_old[y].view(1, 1), logp_ref[y].view(1, 1)
        loss, _, _ = grpo_loss(new, old, ref, torch.zeros(1), torch.ones(1, 1),
                               beta=1.0, kl_estimator=kl_estimator)
        total = total + logp_old[y].exp() * loss              # weight by the sampler
    (grad,) = torch.autograd.grad(total, theta)
    return grad


def _true_gradient(direction):
    theta = START.clone().requires_grad_(True)
    p, q = torch.softmax(theta, 0), torch.softmax(TARGET, 0)
    kl = (p * (p.log() - q.log())).sum() if direction == "reverse" else \
        (q * (q.log() - p.log())).sum()
    (grad,) = torch.autograd.grad(kl, theta)
    return grad


def test_k3_loss_follows_the_forward_kl_and_k2_the_reverse():
    reverse, forward = _true_gradient("reverse"), _true_gradient("forward")
    assert not torch.allclose(reverse, forward, atol=1e-2)   # a real difference here
    assert torch.allclose(_expected_kl_gradient("k3"), forward, atol=1e-6)
    assert torch.allclose(_expected_kl_gradient("k2"), reverse, atol=1e-6)


def test_k2_stays_exact_off_policy():
    # mu > 1: tokens sampled from an older policy; the importance weight corrects it
    older = torch.tensor([0.0, 0.0, 1.0, 1.0, -1.0])
    assert torch.allclose(_expected_kl_gradient("k2", older), _true_gradient("reverse"),
                          atol=1e-6)


def test_logged_kl_is_the_k3_value_for_either_gradient():
    g = torch.Generator().manual_seed(0)
    new = torch.randn(3, 5, generator=g)
    ref = torch.randn(3, 5, generator=g)
    mask = torch.ones(3, 5)
    _, kl3, _ = grpo_loss(new, new, ref, torch.ones(3), mask, kl_estimator="k3")
    _, kl2, _ = grpo_loss(new, new, ref, torch.ones(3), mask, kl_estimator="k2")
    assert kl3 == kl2 > 0


# ---------------------------------------------------------------- config and step

def test_settings_are_validated_and_key_training_only_when_used():
    cfg = tiny_config()
    for key, bad in (("algorithm.loss_normalisation", "mean"), ("algorithm.kl_estimator", "k1")):
        with pytest.raises(ConfigError, match=key.split(".")[1]):
            cfg.with_overrides({key: bad})
    same = cfg.with_overrides({"algorithm.loss_normalisation": "answer",
                               "algorithm.kl_estimator": "k3"})
    assert training_fingerprint(same) == training_fingerprint(cfg)
    for key, value in (("algorithm.loss_normalisation", "token"),
                       ("algorithm.loss_normalisation", "constant"),
                       ("algorithm.kl_estimator", "k2"), ("algorithm.advantage", "group_mean")):
        assert training_fingerprint(cfg.with_overrides({key: value})) != \
            training_fingerprint(cfg)


def test_loss_settings_pass_new_arguments_only_when_used():
    cfg = tiny_config()
    assert loss_settings(cfg) == dict(epsilon=cfg.algorithm.epsilon, beta=cfg.algorithm.beta)
    changed = cfg.with_overrides({"algorithm.loss_normalisation": "constant",
                                  "algorithm.kl_estimator": "k2"})
    assert loss_settings(changed) == dict(
        epsilon=cfg.algorithm.epsilon, beta=cfg.algorithm.beta, normalisation="constant",
        max_tokens=cfg.sampling.max_new_tokens, kl_estimator="k2")


def _length_reward():
    return CompositeReward([RewardComponent("len", lambda t, s: len(t) / 10.0, 1.0)])


def test_a_loss_with_the_older_signature_fails_loudly_on_a_new_setting():
    @LOSSES.register("test_old_signature")
    def old(*args, epsilon, beta):
        return grpo_loss(*args, epsilon=epsilon, beta=beta)

    task = FinancialTask(size=10, train_pool=8)
    pids = build_prompt_ids(tiny_policy(), task.messages(SAMPLE))
    for algorithm, ok in ((dict(loss="test_old_signature"), True),
                          (dict(loss="test_old_signature", kl_estimator="k2"), False)):
        policy = tiny_policy()
        opt = torch.optim.SGD(policy.trainable_parameters(), lr=0.5)
        torch.manual_seed(3)
        cfg = tiny_config(algorithm=algorithm)
        if ok:
            assert not grpo_step(policy, pids, SAMPLE, _length_reward(), opt, cfg).skipped
        else:
            with pytest.raises(TypeError):
                grpo_step(policy, pids, SAMPLE, _length_reward(), opt, cfg)


def test_the_corrected_objective_trains(tmp_path):
    from grpo.training import train
    task = FinancialTask(size=40, train_pool=30)
    results = {}
    for name, algorithm in (("original", {}),
                            ("corrected", dict(advantage="group_mean",
                                               loss_normalisation="constant",
                                               kl_estimator="k2"))):
        cfg = tiny_config(tmp_path / name, algorithm=algorithm,
                          training=dict(steps=3, questions_per_step=2, lr=0.05))
        policy = tiny_policy()
        before = [p.detach().clone() for p in policy.trainable_parameters()]
        res = train(policy, task, cfg, tmp_path / name / "run", log=lambda *a: None)
        moved = sum(float((p.detach() - b).abs().sum())
                    for p, b in zip(policy.trainable_parameters(), before, strict=True))
        results[name] = (res, moved)
        assert moved > 0 and len(res["history"]["loss"]) == 3
    # same rollouts at step 0 (same seed), different update
    assert results["original"][1] != results["corrected"][1]


# ---------------------------------------------------------------- matching beta

def test_group_std_loss_is_the_group_mean_loss_with_a_scaled_beta():
    """The identity behind matched_beta: GRPO's loss at beta equals the mean-centred
    loss at beta * (s + eps), divided by (s + eps)."""
    g = torch.Generator().manual_seed(1)
    rewards = torch.tensor([1.0, 0.0, 0.1, 0.0, 1.0, 0.0])
    s = rewards.std() + 1e-4
    ref = torch.randn(6, 7, generator=g)
    old = torch.randn(6, 7, generator=g)
    mask = (torch.rand(6, 7, generator=g) > 0.3).float()
    grads = []
    for adv, beta, scale in ((group_std(rewards), 0.04, 1.0),
                             (group_mean(rewards), 0.04 * s, 1 / s)):
        new = old.clone().requires_grad_(True)
        loss, _, _ = grpo_loss(new, old, ref, adv, mask, beta=float(beta))
        (loss * scale).backward()
        grads.append(new.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


def test_matched_beta_pools_the_spread_of_groups_with_a_signal():
    import numpy as np

    from grpo.algorithm.advantages import matched_beta
    steps = [[[1, 0, 0, 0, 0, 0], [0.5] * 6, [1, 1, 0, 0, 0.1, 0]],      # one group without signal
             [[1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0.1, 0, 0, 0, 0, 0]]]
    records = [dict(question=[0, 1, 2], reward_std=float(np.mean([np.std(r) for r in groups])),
                    informative=sum(np.std(r) > 0 for r in groups)) for groups in steps]
    informative = [r for groups in steps for r in groups if np.std(r) > 0]
    expected = float(np.mean([np.std(r, ddof=1) for r in informative]))
    out = matched_beta(0.04, records, 6)
    assert out["groups"] == 4
    assert out["spread"] == pytest.approx(expected)
    assert out["beta"] == pytest.approx(0.04 * (expected + 1e-4))
    # one question per update: no "informative" field, a flat group has spread 0
    single = [dict(question=0, reward_std=float(np.std(r))) for r in informative + [[0.5] * 6]]
    assert matched_beta(0.04, single, 6)["spread"] == pytest.approx(expected)
    with pytest.raises(ValueError):
        matched_beta(0.04, [dict(question=[0, 1], reward_std=0.0, informative=0)], 6)
