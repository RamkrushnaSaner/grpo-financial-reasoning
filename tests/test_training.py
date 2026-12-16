"""The real grpo_step and training loop, driven by the tiny CPU policy."""
import os

import numpy as np
import pytest
import torch
from conftest import SAMPLE, make_trained, tiny_config

from grpo.algorithm import build_prompt_ids, grpo_step
from grpo.data import FinancialTask
from grpo.rewards import CompositeReward, RewardComponent, build_reward
from grpo.testing import tiny_policy
from grpo.tracking import read_metrics
from grpo.training import train

TASK = FinancialTask(version=1)


def _length_reward():
    # reward varies with completion length, guaranteeing a non-degenerate group
    return CompositeReward([RewardComponent("len", lambda t, s: len(t) / 10.0, 1.0)])


def _step(policy, cfg, reward, lr=0.5, opt=None):
    opt = opt or torch.optim.SGD(policy.trainable_parameters(), lr=lr)
    return grpo_step(policy, build_prompt_ids(policy, TASK.messages(SAMPLE)), SAMPLE, reward,
                     opt, cfg)


def test_step_updates_only_lora_and_ratio_is_exactly_one(policy, cfg):
    torch.manual_seed(3)
    base_before = policy.model.base.weight.clone()
    res = _step(policy, cfg, _length_reward())
    assert not res.skipped and np.isfinite(res.loss) and res.grad_norm > 0
    assert res.clip_frac == 0.0 and res.ratio_dev < 1e-6       # mu=1, dropout=0
    assert res.kl >= 0.0 and len(res.texts) == cfg.algorithm.group_size
    assert policy.is_trained()                                  # LoRA moved
    assert torch.equal(policy.model.base.weight, base_before)    # base frozen


def test_step_skips_degenerate_group(policy, cfg):
    res = _step(policy, cfg, CompositeReward([RewardComponent("c", lambda t, s: 1.0, 1.0)]))
    assert res.skipped and res.grad_norm is None and not policy.is_trained()


def test_mu_greater_than_one_engages_clipping(policy, tmp_path):
    torch.manual_seed(3)
    res = _step(policy, tiny_config(tmp_path, algorithm=dict(mu=4)), _length_reward(), lr=5.0)
    assert res.clip_frac > 0.0


def test_lora_dropout_breaks_the_ratio_identity(cfg):
    """Reproduces the Run 6 finding on CPU: logp_old is scored in eval mode and
    logp_new in train mode, so dropout makes rho != 1 even at mu=1."""
    p = make_trained(tiny_policy(lora_dropout=0.5))
    torch.manual_seed(3)
    res = _step(p, cfg, _length_reward(), lr=0.1)
    assert not res.skipped and res.ratio_dev > 1e-3


def test_train_writes_metrics_and_caches_weights_not_just_metrics(policy, cfg, tmp_path):
    run_dir = tmp_path / "run"
    result = train(policy, TASK, cfg, run_dir, log=lambda *a: None)
    mag = policy.adapter_magnitude()
    assert mag > 0 and len(result["history"]["kl"]) == cfg.training.steps
    lines = read_metrics(run_dir / "metrics.jsonl")
    assert [r["step"] for r in lines] == list(range(1, cfg.training.steps + 1))
    for key in ("loss", "grad_norm", "kl", "exact_rate", "format_rate", "partial_mass",
                "reward_mean", "reward_std", "n_distinct", "pass_at_g", "var_correct_graded"):
        assert key in lines[0], key
    policy.reset()
    cached = train(policy, TASK, cfg, run_dir, log=lambda *a: None)    # cache hit
    assert policy.adapter_magnitude() == pytest.approx(mag)            # weights restored
    assert cached["history"] == result["history"]


def test_changed_settings_invalidate_the_training_cache(policy, cfg, tmp_path):
    run_dir = tmp_path / "run"
    first = train(policy, TASK, cfg, run_dir, log=lambda *a: None)
    msgs = []
    second = train(policy, TASK, cfg.with_overrides({"training.steps": 3}), run_dir,
                   log=msgs.append)
    assert any("stale" in m for m in msgs)
    assert second["fingerprint"] != first["fingerprint"] and len(second["history"]["kl"]) == 3


def test_missing_adapter_file_forces_retraining(policy, cfg, tmp_path):
    run_dir = tmp_path / "run"
    train(policy, TASK, cfg, run_dir, log=lambda *a: None)
    os.remove(run_dir / "adapter.pt")
    policy.reset()
    train(policy, TASK, cfg, run_dir, log=lambda *a: None)
    assert policy.is_trained() and (run_dir / "adapter.pt").exists()


def test_gated_reward_trains(policy, tmp_path):
    cfg = tiny_config(tmp_path, reward=dict(components=[
        dict(name="correct_gated", params=dict(lam=0.3, kappa=0.2)),
        dict(name="format", weight=0.1)]))
    result = train(policy, TASK, cfg, tmp_path / "g", log=lambda *a: None)
    assert "var_correct_gated" in result["history"]


def test_reward_is_built_from_config(cfg):
    r = build_reward(cfg.reward, TASK)
    assert r.describe() == {"correct_graded": 1.0, "format": 0.1}


def test_step_ends_answers_on_every_stop_token(policy, cfg, monkeypatch):
    """Regression: an answer ending on a second stop id (here 0, also the pad id)
    must not be scored into its padding."""
    from types import SimpleNamespace

    import grpo.algorithm.step as step_mod
    plen = 4
    seqs = torch.tensor([[5, 6, 7, 8, 9, 10, 1, 0],          # stops on 1
                         [5, 6, 7, 8, 9, 0, 0, 0],           # stops on 0
                         [5, 6, 7, 8, 9, 10, 11, 12]] * 2)   # never stops
    monkeypatch.setattr(step_mod, "generate_group", lambda *a, **k: (seqs, plen))
    policy.model.generation_config = SimpleNamespace(eos_token_id=[1, 0])
    res = _step(policy, cfg, _length_reward())
    assert res.completion_lengths == [3, 2, 4] * 2


def test_partial_credit_telemetry_ignores_the_training_lambda(tmp_path):
    """Regression: measuring partial credit at each run's own lambda made the metric
    scale with the hyperparameter (it inflated a reported signal ~13x)."""
    from grpo.algorithm import StepResult
    from grpo.training import rollout_telemetry
    sample = {"answer": 39.0, "answer_type": "percentage"}
    texts = ["Answer: 37.33", "Answer: 39"]
    tel = {}
    for lam in (0.3, 0.45):
        cfg = tiny_config(tmp_path, reward=dict(components=[
            dict(name="correct_graded", params=dict(lam=lam, kappa=0.2))]))
        reward = build_reward(cfg.reward, TASK)
        totals, rows = reward.score_group(texts, sample)
        res = StepResult(loss=0.0, texts=texts, rewards=totals, breakdown=rows,
                         completion_lengths=[5, 5])
        tel[lam] = rollout_telemetry(TASK, res, sample, reward, cfg)["partial_mass"]
    assert tel[0.3] == tel[0.45] == pytest.approx(0.2422, abs=1e-3)


# ---------------------------------------------------------------- non-finite guard
def _nan_loss_registered():
    from grpo.algorithm import LOSSES, grpo_loss
    if "test_nan_loss" not in LOSSES:
        @LOSSES.register("test_nan_loss")
        def nan_loss(*args, epsilon, beta):
            loss, kl, cf = grpo_loss(*args, epsilon=epsilon, beta=beta)
            return loss * float("nan"), kl, cf
    return "test_nan_loss"


def test_nonfinite_loss_applies_no_update(policy, tmp_path):
    """One NaN update would write NaN into every adapter weight."""
    cfg = tiny_config(tmp_path, algorithm=dict(loss=_nan_loss_registered()))
    torch.manual_seed(3)
    before = policy.snapshot()
    res = _step(policy, cfg, _length_reward())
    assert res.nonfinite and not res.skipped and res.loss is None
    assert all(torch.equal(before[k], v) for k, v in policy.snapshot().items())


def test_training_stops_after_too_many_nonfinite_updates(policy, tmp_path):
    cfg = tiny_config(tmp_path, algorithm=dict(loss=_nan_loss_registered(),
                                               advantage=_always_signal_registered()),
                      training=dict(steps=4, window=2, max_nonfinite_steps=1))
    msgs = []
    with pytest.raises(RuntimeError, match="non-finite updates"):
        train(policy, TASK, cfg, tmp_path / "run", log=msgs.append)
    assert sum("non-finite loss or gradient" in m for m in msgs) == 2
    assert not policy.is_trained()


def _always_signal_registered():
    from grpo.algorithm import ADVANTAGES
    if "test_always_signal" not in ADVANTAGES:
        @ADVANTAGES.register("test_always_signal")
        def always(rewards):
            return torch.linspace(-1.0, 1.0, len(rewards))
    return "test_always_signal"


def test_first_update_starts_at_the_reference(policy, tmp_path):
    """Before the first update the adapter is pristine, so policy == reference and the
    first update's KL is zero: the run summary records it."""
    cfg = tiny_config(tmp_path, algorithm=dict(advantage=_always_signal_registered()))
    msgs = []
    result = train(policy, TASK, cfg, tmp_path / "run", log=msgs.append)
    s = result["summary"]
    assert s["first_update_kl"] is not None and s["first_update_kl"] < 1e-6
    assert s["nonfinite_steps"] == 0
    assert not any("did not start at the reference" in m for m in msgs)


# ---------------------------------------------------------------- telemetry
def test_step_reports_truncation_and_entropy(policy, cfg):
    torch.manual_seed(3)
    res = _step(policy, cfg, _length_reward())
    assert len(res.truncated) == cfg.algorithm.group_size
    budget = cfg.sampling.max_new_tokens
    assert all(L == budget for L, t in zip(res.completion_lengths, res.truncated, strict=True)
               if t)
    assert res.entropy is not None and 0.0 < res.entropy <= np.log(20) + 1e-6


def test_training_logs_truncation_entropy_and_all_wrong_groups(policy, cfg, tmp_path):
    result = train(policy, TASK, cfg, tmp_path / "run", log=lambda *a: None)
    first = read_metrics(tmp_path / "run" / "metrics.jsonl")[0]
    for key in ("all_wrong", "trunc_rate", "entropy", "nonfinite", "strict_rate"):
        assert key in first, key
    assert 0.0 <= first["trunc_rate"] <= 1.0 and first["all_wrong"] in (0.0, 1.0)
    assert first["strict_rate"] <= first["exact_rate"]     # strict implies lenient
    for key in ("all_wrong_first", "all_wrong_last", "trunc_rate_mean", "entropy_first",
                "entropy_last", "nonfinite_steps", "first_update_kl", "strict_first",
                "strict_last"):
        assert key in result["summary"], key


# ---------------------------------------------------------------- checkpoints and resume
class _Disconnect(Exception):
    """Stands in for a Colab runtime dying mid-training."""


def _dies_after(n_steps):
    import grpo.training as training
    real, calls = training.grpo_batch_step, {"n": 0}

    def step(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > n_steps:
            raise _Disconnect
        return real(*args, **kwargs)
    return step


def _ckpt_cfg(tmp_path, **training):
    return tiny_config(tmp_path, training={**dict(steps=8, window=4, checkpoint_every=3),
                                           **training})


def _same(a, b):
    import json
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _interrupted_run(tmp_path, monkeypatch, cfg, after=7):
    import grpo.training as training
    run_dir = tmp_path / "run"
    monkeypatch.setattr(training, "grpo_batch_step", _dies_after(after))
    with pytest.raises(_Disconnect):
        train(tiny_policy(), TASK, cfg, run_dir, log=lambda *a: None)
    monkeypatch.undo()
    return run_dir


def _assert_matches_uninterrupted(tmp_path, cfg, policy, result, run_dir):
    ref_policy = tiny_policy()
    ref = train(ref_policy, TASK, cfg, tmp_path / "ref", log=lambda *a: None)
    for k, v in ref_policy.snapshot().items():
        assert torch.equal(policy.snapshot()[k], v), k
    assert _same(result["history"], ref["history"]) and result["samples"] == ref["samples"]
    assert read_metrics(run_dir / "metrics.jsonl") == read_metrics(tmp_path / "ref" /
                                                                 "metrics.jsonl")


def test_interrupted_training_resumes_bit_for_bit(tmp_path, monkeypatch):
    """Killed after 7 of 8 steps (checkpoints after steps 3 and 6), then resumed
    in a fresh policy object: same adapter, history and metrics stream as a run
    that was never interrupted; step 7 is logged once, not twice."""
    cfg = _ckpt_cfg(tmp_path)
    run_dir = _interrupted_run(tmp_path, monkeypatch, cfg)
    assert (run_dir / "checkpoint.pt").exists() and (run_dir / "checkpoint.prev.pt").exists()
    assert len(read_metrics(run_dir / "metrics.jsonl")) == 7
    logs, policy = [], tiny_policy()
    result = train(policy, TASK, cfg, run_dir, log=logs.append)
    assert any("resumed from the checkpoint after step 6/8" in m for m in logs)
    _assert_matches_uninterrupted(tmp_path, cfg, policy, result, run_dir)
    assert not list(run_dir.glob("checkpoint*"))                   # removed when finished


def test_unreadable_checkpoint_falls_back_to_the_previous_one(tmp_path, monkeypatch):
    """A disconnect while Drive was still syncing can leave the newest file
    truncated: the run resumes from the one before and still ends identical."""
    cfg = _ckpt_cfg(tmp_path)
    run_dir = _interrupted_run(tmp_path, monkeypatch, cfg)
    (run_dir / "checkpoint.pt").write_bytes(b"truncated")
    logs, policy = [], tiny_policy()
    result = train(policy, TASK, cfg, run_dir, log=logs.append)
    assert any("unreadable" in m for m in logs)
    assert any("resumed from the checkpoint after step 3/8" in m for m in logs)
    _assert_matches_uninterrupted(tmp_path, cfg, policy, result, run_dir)


def test_checkpoint_from_other_settings_is_not_resumed(tmp_path, monkeypatch):
    run_dir = _interrupted_run(tmp_path, monkeypatch, _ckpt_cfg(tmp_path))
    logs = []
    train(tiny_policy(), TASK, _ckpt_cfg(tmp_path, lr=2e-5), run_dir, log=logs.append)
    assert any("other settings: ignored" in m for m in logs)
    assert not any("resumed" in m for m in logs)


def test_checkpoint_cadence_never_changes_a_fingerprint(tmp_path):
    """How often progress is saved cannot change a result, so it must not
    invalidate cached stages either."""
    from grpo.config import fingerprint_of
    from grpo.experiment import EVAL_KEYS
    from grpo.training import TRAINING_SECTIONS
    cfg = _ckpt_cfg(tmp_path)
    other = cfg.with_overrides({"training.checkpoint_every": 0, "evaluation.save_every": 1})
    for keys in (TRAINING_SECTIONS, EVAL_KEYS, ("training", "evaluation")):
        assert fingerprint_of(cfg, keys) == fingerprint_of(other, keys)
    assert fingerprint_of(cfg, ("training",)) != \
        fingerprint_of(cfg.with_overrides({"training.lr": 2e-5}), ("training",))


def test_no_checkpoints_when_disabled(tmp_path, monkeypatch):
    run_dir = _interrupted_run(tmp_path, monkeypatch, _ckpt_cfg(tmp_path, checkpoint_every=0))
    assert not list(run_dir.glob("checkpoint*"))


# ---------------------------------------------------------------- progress chart
class _StrictByLength(FinancialTask):
    """Strict-correct when the answer's length is a multiple of 3, so the progress
    chart's numbers vary with what the policy generates (the tiny model is never
    really right)."""

    def is_correct_strict(self, text, sample):
        return len(text) % 3 == 0


CURVE_TASK = _StrictByLength(version=1)


def _curve_cfg(tmp_path, **evaluation):
    return tiny_config(tmp_path, training=dict(steps=8, window=4, checkpoint_every=3, lr=0.05),
                       evaluation={**dict(n=6, k=3, curve_every=3, curve_n=4, curve_k=3),
                                   **evaluation})


def _points(curve):
    return [{k: v for k, v in p.items() if k != "seconds"} for p in curve]


def test_progress_chart_does_not_change_training(tmp_path):
    """The mini-tests draw random numbers (k samples per question), but the RNG state is
    restored after each, so training is bit-for-bit the run without the chart."""
    off, on = _curve_cfg(tmp_path, curve_every=0), _curve_cfg(tmp_path)
    p_off, p_on = tiny_policy(), tiny_policy()
    r_off = train(p_off, CURVE_TASK, off, tmp_path / "off", log=lambda *a: None)
    r_on = train(p_on, CURVE_TASK, on, tmp_path / "on", log=lambda *a: None)
    for k, v in p_off.snapshot().items():
        assert torch.equal(p_on.snapshot()[k], v), k
    assert _same(r_on["history"], r_off["history"]) and r_on["samples"] == r_off["samples"]
    assert read_metrics(tmp_path / "on" / "metrics.jsonl") == \
        read_metrics(tmp_path / "off" / "metrics.jsonl")
    assert "curve" not in r_off
    assert [p["step"] for p in r_on["curve"]] == [0, 3, 6, 8]       # before, every 3, last
    assert all(p["n"] == 4 and p["k"] == 3 and p["sampled_strict"] is not None
               for p in r_on["curve"])
    assert len({p["sampled_strict"] for p in r_on["curve"]}) > 1      # it measures something


def test_progress_chart_first_and_last_points_are_full_evaluations(tmp_path):
    """Step 0 is the base model and the last point the trained one, each exactly as a
    separate evaluation of the same questions with the same settings."""
    from grpo.evaluation import evaluate
    cfg = _curve_cfg(tmp_path)
    policy = tiny_policy()
    first = evaluate(policy, CURVE_TASK, cfg, n=4, k=3, show=0, log=lambda *a: None)
    result = train(policy, CURVE_TASK, cfg, tmp_path / "run", log=lambda *a: None)
    last = evaluate(policy, CURVE_TASK, cfg, n=4, k=3, show=0, log=lambda *a: None)
    assert (first["pass@1_strict"], first["mean_len"]) != (last["pass@1_strict"], last["mean_len"])
    for point, ev in ((result["curve"][0], first), (result["curve"][-1], last)):
        assert (point["greedy_strict"], point["sampled_strict"], point["format"],
                point["mean_len"]) == (ev["acc_strict"], ev["pass@1_strict"], ev["format"],
                                       ev["mean_len"])


def test_interrupted_training_resumes_its_progress_chart(tmp_path, monkeypatch):
    """Killed after 7 of 8 steps: the checkpoint after step 6 holds the points for steps
    0, 3 and 6, so the resumed run ends with the chart and the training of an
    uninterrupted one."""
    import grpo.training as training
    cfg = _curve_cfg(tmp_path)
    run_dir = tmp_path / "run"
    monkeypatch.setattr(training, "grpo_batch_step", _dies_after(7))
    with pytest.raises(_Disconnect):
        train(tiny_policy(), CURVE_TASK, cfg, run_dir, log=lambda *a: None)
    monkeypatch.undo()
    logs, policy = [], tiny_policy()
    result = train(policy, CURVE_TASK, cfg, run_dir, log=logs.append)
    assert any("resumed from the checkpoint after step 6/8" in m for m in logs)
    ref_policy = tiny_policy()
    ref = train(ref_policy, CURVE_TASK, cfg, tmp_path / "ref", log=lambda *a: None)
    for k, v in ref_policy.snapshot().items():
        assert torch.equal(policy.snapshot()[k], v), k
    assert _same(result["history"], ref["history"])
    assert _points(result["curve"]) == _points(ref["curve"])
    assert [p["step"] for p in result["curve"]] == [0, 3, 6, 8]


def test_progress_chart_settings_key_the_training_cache_only_when_on(tmp_path):
    from grpo.config import ConfigError, fingerprint_of
    from grpo.training import TRAINING_SECTIONS, training_fingerprint
    off = _curve_cfg(tmp_path, curve_every=0)
    assert training_fingerprint(off) == fingerprint_of(off, TRAINING_SECTIONS)   # as before
    assert training_fingerprint(off.with_overrides({"evaluation.curve_n": 2})) == \
        training_fingerprint(off)
    on = _curve_cfg(tmp_path)
    assert training_fingerprint(on) != training_fingerprint(off)
    assert training_fingerprint(on.with_overrides({"evaluation.curve_n": 2})) != \
        training_fingerprint(on)
    with pytest.raises(ConfigError, match="curve_n"):
        on.with_overrides({"evaluation.curve_n": 7})                # more than evaluation.n
    off.with_overrides({"evaluation.curve_n": 7})                   # chart off: not checked


# ---------------------------------------------------------------- several questions per step
def test_training_with_several_questions_per_step(tmp_path):
    """B = 2: step k trains on questions 2k and 2k+1 of the fixed schedule (steps * B
    long), and records them with how many of their groups carried a signal."""
    cfg = _ckpt_cfg(tmp_path, steps=4, questions_per_step=2, checkpoint_every=0)
    result = train(tiny_policy(), TASK, cfg, tmp_path / "run", log=lambda *a: None)
    records = read_metrics(tmp_path / "run" / "metrics.jsonl")
    schedule = TASK.schedule(8, cfg.training.schedule_seed)
    assert [r["question"] for r in records] == [schedule[i:i + 2] for i in (0, 2, 4, 6)]
    assert all(0 <= r["informative"] <= 2 for r in records)
    assert len(result["history"]["informative"]) == 4 and result["summary"]["steps"] == 4


def test_interrupted_batched_training_resumes_bit_for_bit(tmp_path, monkeypatch):
    """B = 2, killed after 7 of 8 steps (checkpoints after 3 and 6): the resumed run ends
    with the adapter, history and metrics of an uninterrupted one."""
    cfg = _ckpt_cfg(tmp_path, questions_per_step=2)
    run_dir = _interrupted_run(tmp_path, monkeypatch, cfg)
    logs, policy = [], tiny_policy()
    result = train(policy, TASK, cfg, run_dir, log=logs.append)
    assert any("resumed from the checkpoint after step 6/8" in m for m in logs)
    _assert_matches_uninterrupted(tmp_path, cfg, policy, result, run_dir)
