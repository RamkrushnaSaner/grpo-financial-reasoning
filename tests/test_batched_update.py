"""Several questions per GRPO update (``training.questions_per_step``): the batched
rollout layout, the averaged gradient, and the edge cases of a batch."""
from types import SimpleNamespace

import pytest
import torch
from conftest import make_trained, tiny_config

import grpo.algorithm.step as step_mod
from grpo.algorithm import (
    build_prompt_ids,
    generate_group,
    generate_groups,
    grpo_batch_step,
    grpo_loss,
    grpo_step,
)
from grpo.data import FinancialTask
from grpo.rewards import CompositeReward, RewardComponent
from grpo.testing import tiny_policy

TASK = FinancialTask(version=1)
SAMPLES = [TASK[i] for i in TASK.schedule(3, 7)]


def _cfg(**algorithm):
    return tiny_config(training=dict(grad_clip=1e9), algorithm=algorithm)


def _reward(fn=lambda t, s: len(t) / 10.0):
    return CompositeReward([RewardComponent("len", fn, 1.0)])


def _prompts(policy, samples=SAMPLES):
    return [build_prompt_ids(policy, TASK.messages(s)) for s in samples]


def _delta(policy, before):
    return {k: v - before[k] for k, v in policy.snapshot().items()}


def _fixed_rollouts(policy, prompts, cfg):
    torch.manual_seed(3)
    return [generate_group(policy, p, cfg.algorithm.group_size, cfg.sampling) for p in prompts]


# ---------------------------------------------------------------- rollout layout
def test_batched_rollouts_come_back_in_the_one_question_layout():
    """Prompts of different lengths in one call (near-zero temperature, so the draws
    are the greedy ones): each group equals the group generated for its question
    alone, padding removed and cut to the group's longest answer."""
    policy = make_trained(tiny_policy())
    sampling = _cfg().sampling.__class__(temperature=1e-4, max_new_tokens=10)
    prompts = [torch.tensor([[2, 3]]), torch.tensor([[4, 5, 6, 7, 8]]), torch.tensor([[9]])]
    alone = [generate_group(policy, p, 3, sampling) for p in prompts]
    together = generate_groups(policy, prompts, 3, sampling)
    for (a, pa), (b, pb) in zip(alone, together, strict=True):
        assert pa == pb and torch.equal(a, b)


# ---------------------------------------------------------------- the update
def test_batched_gradient_is_the_mean_of_the_questions_gradients(monkeypatch):
    """With the same rollouts, one batched SGD step moves the adapter by the mean of
    the moves each question would make alone (gradient clipping off)."""
    cfg, reward = _cfg(), _reward()
    policy = make_trained(tiny_policy())
    start = policy.snapshot()
    prompts = _prompts(policy)
    groups = _fixed_rollouts(policy, prompts, cfg)
    alone = []
    for j, s in enumerate(SAMPLES):
        policy.restore(start)
        monkeypatch.setattr(step_mod, "generate_group", lambda *a, j=j, **k: groups[j])
        r = grpo_step(policy, prompts[j], s, reward, torch.optim.SGD(
            policy.trainable_parameters(), lr=1.0), cfg)
        assert r.loss is not None
        alone.append(_delta(policy, start))
    policy.restore(start)
    monkeypatch.setattr(step_mod, "generate_groups", lambda *a, **k: groups)
    res = grpo_batch_step(policy, prompts, SAMPLES, reward,
                          torch.optim.SGD(policy.trainable_parameters(), lr=1.0), cfg)
    assert res.informative == 3 and not res.skipped
    for k, v in _delta(policy, start).items():
        expected = sum(d[k] for d in alone) / 3
        assert torch.allclose(v, expected, atol=1e-6), k
    assert res.ratio_dev == 0.0                                   # rho == 1 at mu = 1


def test_groups_without_signal_are_left_out_of_the_mean(monkeypatch):
    """A question whose answers all got the same reward teaches nothing: the update is
    the other question's, at full size, not diluted by the uninformative one."""
    cfg = _cfg()
    reward = _reward(lambda t, s: len(t) / 10.0 if s is SAMPLES[0] else 1.0)
    policy = make_trained(tiny_policy())
    start, prompts = policy.snapshot(), _prompts(policy, SAMPLES[:2])
    groups = _fixed_rollouts(policy, prompts, cfg)
    monkeypatch.setattr(step_mod, "generate_group", lambda *a, **k: groups[0])
    grpo_step(policy, prompts[0], SAMPLES[0], reward,
              torch.optim.SGD(policy.trainable_parameters(), lr=1.0), cfg)
    only_first = _delta(policy, start)
    policy.restore(start)
    monkeypatch.setattr(step_mod, "generate_groups", lambda *a, **k: groups)
    res = grpo_batch_step(policy, prompts, SAMPLES[:2], reward,
                          torch.optim.SGD(policy.trainable_parameters(), lr=1.0), cfg)
    assert res.informative == 1 and res.groups[1].loss is None and res.groups[0].loss is not None
    for k, v in _delta(policy, start).items():
        assert torch.allclose(v, only_first[k], atol=1e-6), k


def test_a_batch_without_any_signal_applies_no_update():
    cfg, policy = _cfg(), make_trained(tiny_policy())
    start = policy.snapshot()
    res = grpo_batch_step(policy, _prompts(policy), SAMPLES, _reward(lambda t, s: 1.0),
                          torch.optim.SGD(policy.trainable_parameters(), lr=1.0), cfg)
    assert res.skipped and res.informative == 0 and res.loss is None
    assert all(torch.equal(v, start[k]) for k, v in policy.snapshot().items())
    assert len(res.groups) == 3 and all(len(g.texts) == cfg.algorithm.group_size
                                        for g in res.groups)


def test_one_non_finite_group_stops_the_whole_update(monkeypatch):
    calls = {"n": 0}

    def second_is_nan(*args, **kwargs):
        loss, kl, clip = grpo_loss(*args, **kwargs)
        calls["n"] += 1
        return (loss * float("nan") if calls["n"] == 2 else loss), kl, clip
    monkeypatch.setattr(step_mod, "LOSSES", SimpleNamespace(get=lambda name: second_is_nan))
    cfg, policy = _cfg(), make_trained(tiny_policy())
    start = policy.snapshot()
    res = grpo_batch_step(policy, _prompts(policy), SAMPLES, _reward(),
                          torch.optim.SGD(policy.trainable_parameters(), lr=1.0), cfg)
    assert res.nonfinite and res.loss is None and not res.skipped
    assert all(g.loss is None for g in res.groups)
    assert all(torch.equal(v, start[k]) for k, v in policy.snapshot().items())


def test_inner_epochs_apply_one_step_each(monkeypatch):
    """mu = 2: two optimizer steps over the same rollouts; rho is still exactly 1 at
    the first epoch."""
    policy = make_trained(tiny_policy())
    start, prompts = policy.snapshot(), _prompts(policy, SAMPLES[:2])
    groups = _fixed_rollouts(policy, prompts, _cfg())
    monkeypatch.setattr(step_mod, "generate_groups", lambda *a, **k: groups)
    moves = []
    for mu in (1, 2):
        policy.restore(start)
        res = grpo_batch_step(policy, prompts, SAMPLES[:2], _reward(),
                              torch.optim.SGD(policy.trainable_parameters(), lr=0.5), _cfg(mu=mu))
        assert res.ratio_dev == 0.0
        moves.append(_delta(policy, start))
    assert any(not torch.allclose(moves[0][k], moves[1][k]) for k in moves[0])


def test_batched_step_ends_answers_on_every_stop_token(monkeypatch):
    """As for one question: an answer ending on a second stop id (0, also the pad id)
    is not scored into its padding."""
    policy = tiny_policy()
    policy.model.generation_config = SimpleNamespace(eos_token_id=[1, 0])
    plen = 4
    seqs = torch.tensor([[5, 6, 7, 8, 9, 10, 1, 0], [5, 6, 7, 8, 9, 0, 0, 0],
                         [5, 6, 7, 8, 9, 10, 11, 12]] * 2)
    monkeypatch.setattr(step_mod, "generate_groups", lambda *a, **k: [(seqs, plen)] * 2)
    res = grpo_batch_step(policy, _prompts(policy, SAMPLES[:2]), SAMPLES[:2], _reward(),
                          torch.optim.SGD(policy.trainable_parameters(), lr=0.1), _cfg())
    assert [g.completion_lengths for g in res.groups] == [[3, 2, 4] * 2] * 2


def test_one_question_per_step_is_the_original_step():
    """B = 1 delegates to grpo_step: same draws, same update, same numbers."""
    cfg = _cfg()
    a, b = make_trained(tiny_policy()), make_trained(tiny_policy())
    prompt = _prompts(a, SAMPLES[:1])
    torch.manual_seed(5)
    r1 = grpo_step(a, prompt[0], SAMPLES[0], _reward(), torch.optim.SGD(
        a.trainable_parameters(), lr=0.5), cfg)
    torch.manual_seed(5)
    r2 = grpo_batch_step(b, prompt, SAMPLES[:1], _reward(), torch.optim.SGD(
        b.trainable_parameters(), lr=0.5), cfg)
    assert (r2.loss, r2.kl, r2.grad_norm, r2.texts) == (r1.loss, r1.kl, r1.grad_norm, r1.texts)
    assert all(torch.equal(v, a.snapshot()[k]) for k, v in b.snapshot().items())


def test_step_telemetry_is_the_mean_over_the_questions():
    from grpo.training import _mean_telemetry
    tels = [dict(strict_rate=0.5, entropy=None, comp_var={"len": 1.0}),
            dict(strict_rate=1.0, entropy=2.0, comp_var={"len": 3.0})]
    assert _mean_telemetry(tels) == dict(strict_rate=0.75, entropy=2.0, comp_var={"len": 2.0})
    assert _mean_telemetry(tels[:1]) is tels[0]


def test_questions_per_step_is_validated_and_keys_training_only_when_used():
    from grpo.config import ConfigError, fingerprint_of
    from grpo.training import TRAINING_SECTIONS, training_fingerprint
    cfg = tiny_config()
    with pytest.raises(ConfigError, match="questions_per_step"):
        cfg.with_overrides({"training.questions_per_step": 0})
    one = cfg.with_overrides({"training.questions_per_step": 1})
    assert training_fingerprint(one) == fingerprint_of(cfg, TRAINING_SECTIONS)   # as before
    assert training_fingerprint(cfg.with_overrides({"training.questions_per_step": 4})) != \
        training_fingerprint(one)


# ---------------------------------------------------------------- one pass at mu = 1
_PER_TOKEN_LOGPS = step_mod.per_token_logps


def _run(policy, prompts, samples, cfg, single, monkeypatch):
    """One update with the single pass forced on or off; returns the result, the
    adapter change and how many log-prob passes it made."""
    calls = []
    real = _PER_TOKEN_LOGPS                      # the original, not an earlier wrapper

    def counting(*args, **kwargs):
        calls.append(kwargs.get("use_adapter", True))
        return real(*args, **kwargs)

    monkeypatch.setattr(step_mod, "per_token_logps", counting)
    monkeypatch.setattr(step_mod, "one_pass", lambda p, c: single)
    before = policy.snapshot()
    opt = torch.optim.SGD(policy.trainable_parameters(), lr=0.5)
    torch.manual_seed(3)
    if len(prompts) == 1:
        res = grpo_step(policy, prompts[0], samples[0], _reward(), opt, cfg)
    else:
        res = grpo_batch_step(policy, prompts, samples, _reward(), opt, cfg)
    return res, _delta(policy, before), calls


@pytest.mark.parametrize("questions", [1, 3])
def test_the_single_pass_at_mu_1_changes_nothing_but_the_work(questions, monkeypatch):
    """At mu = 1 without dropout the rollout policy is the updated one: skipping its
    own log-prob pass gives the same update, the same entropy and the same telemetry
    bit for bit, with one pass fewer per question (reference + update, not three)."""
    cfg = _cfg()
    results = {}
    for single in (False, True):
        policy = make_trained(tiny_policy())
        prompts = _prompts(policy)[:questions]
        results[single] = _run(policy, prompts, SAMPLES[:questions], cfg, single, monkeypatch)
    (r3, d3, c3), (r2, d2, c2) = results[False], results[True]
    assert all(torch.equal(d3[k], d2[k]) for k in d3)
    groups3 = r3.groups if questions > 1 else [r3]
    groups2 = r2.groups if questions > 1 else [r2]
    assert [g.entropy for g in groups3] == [g.entropy for g in groups2]
    assert (r3.loss, r3.kl, r3.ratio_dev) == (r2.loss, r2.kl, r2.ratio_dev) and r2.ratio_dev == 0.0
    informative = r3.informative if questions > 1 else 1
    assert len(c3) == 3 * informative and len(c2) == 2 * informative


def test_the_rollout_pass_is_kept_when_it_differs():
    """Dropout anywhere in the model, or more than one inner epoch, keeps it."""
    cfg = _cfg()
    assert step_mod.one_pass(tiny_policy(), cfg)
    assert not step_mod.one_pass(tiny_policy(lora_dropout=0.1), cfg)
    assert not step_mod.one_pass(tiny_policy(), _cfg(mu=2))
    policy = tiny_policy()
    policy.model.config = SimpleNamespace(attention_dropout=0.1)
    assert not step_mod.one_pass(policy, cfg)
    policy.model.config = SimpleNamespace(attention_dropout=0.0)
    assert step_mod.one_pass(policy, cfg)
