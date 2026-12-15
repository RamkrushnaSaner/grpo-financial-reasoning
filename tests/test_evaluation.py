import pytest
from conftest import SAMPLE, make_trained

from grpo.data import FinancialTask
from grpo.evaluation import (
    ask_both,
    compare,
    evaluate,
    format_comparison,
    render_ab,
    run_probes,
    summarize_probes,
)
from grpo.stats import (
    holm,
    mcnemar_exact,
    mean_sd,
    paired_binary,
    paired_bootstrap_ci,
    standard_error_pp,
    window_mean,
)

TASK = FinancialTask(version=1)


# ---------------------------------------------------------------- held-out evaluation
def test_evaluate_returns_bounded_metrics_and_one_record_per_question(policy, cfg):
    r = evaluate(policy, TASK, cfg)
    for k in ("acc_overall", "format", "pass@1", f"pass@{cfg.evaluation.k}"):
        assert 0.0 <= r[k] <= 1.0
    assert r["n"] == cfg.evaluation.n and len(r["records"]) == cfg.evaluation.n
    rec = r["records"][0]
    assert rec["index"] == TASK.train_pool and {"correct", "format", "tokens", "text",
                                                 "pass_at_1", "pass_at_k"} <= set(rec)
    assert sum(r[f"n_{g}"] for g in ("1step", "2step") if f"n_{g}" in r) == r["n"]


def test_sampled_metrics_are_reproducible(policy, cfg):
    make_trained(policy, scale=2.0)
    a, b = evaluate(policy, TASK, cfg), evaluate(policy, TASK, cfg)
    assert [x["n_correct"] for x in a["records"]] == [x["n_correct"] for x in b["records"]]
    assert [x["text"] for x in a["records"]] == [x["text"] for x in b["records"]]


# ---------------------------------------------------------------- probes
def test_ask_both_with_sampling_restores_adapter(policy, cfg):
    """Regression for the reused-context-manager crash, which only fired with sampling."""
    make_trained(policy, scale=2.0)
    mag = policy.adapter_magnitude()
    out = ask_both(policy, TASK, SAMPLE, cfg, n_samples=3)
    assert set(out) == {"BASE", "TRAINED"} and "pass_k" in out["TRAINED"]
    assert policy.adapter_magnitude() == pytest.approx(mag)
    assert "TRAINED" in render_ab(SAMPLE, out)


def test_ask_both_restores_adapter_when_generation_raises(policy, cfg):
    make_trained(policy, scale=2.0)
    mag = policy.adapter_magnitude()

    def boom(*a, **k):
        raise RuntimeError("generation failed")
    policy.model.generate = boom
    with pytest.raises(RuntimeError):
        ask_both(policy, TASK, SAMPLE, cfg)
    assert policy.adapter_magnitude() == pytest.approx(mag)      # NOT left at base


def test_run_probes_and_summary(policy, cfg):
    make_trained(policy)
    qs = [dict(SAMPLE, id="A1", capability="x", expect="IMPROVE"),
          dict(SAMPLE, id="C1", capability="y", expect="NO CHANGE", answer=None, answer_type=None)]
    rows = run_probes(policy, TASK, qs, cfg, verbose=False)
    assert len(rows) == 2 and rows[1]["base_exact"] is None
    assert "PROBE SUMMARY" in summarize_probes(rows)


# ---------------------------------------------------------------- statistics
def test_mcnemar_exact_values():
    # The two extreme pairings consistent with Run 6's 10/60 -> 26/60 accuracy.
    assert mcnemar_exact(10, 26) == pytest.approx(0.0113, abs=1e-4)
    assert mcnemar_exact(0, 16) == pytest.approx(3.05e-5, rel=1e-2)
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(3, 3) == 1.0


def test_paired_binary_counts_changed_questions():
    t = paired_binary([True, True, False, False], [True, False, True, True])
    assert (t["worse"], t["better"], t["before"], t["after"]) == (1, 2, 0.5, 0.75)


def test_paired_bootstrap_is_deterministic_and_brackets_the_mean():
    a = paired_bootstrap_ci([0, 0, 0, 0], [1, 1, 0, 1])
    assert a == paired_bootstrap_ci([0, 0, 0, 0], [1, 1, 0, 1])
    assert a["ci_low"] <= a["mean_diff"] == 0.75 <= a["ci_high"]


def test_window_mean_and_standard_error():
    s = [0.0] * 5 + [1.0] * 5
    assert window_mean(s, True, 5) == 0.0 and window_mean(s, False, 5) == 1.0
    assert window_mean([None, 1.0, 3.0], True, 3) == 2.0
    assert standard_error_pp(60) == pytest.approx(6.45, abs=0.01)


# ---------------------------------------------------------------- comparison
def _ev(correct, fmt, tokens=None):
    recs = [dict(index=400 + i, subgroup="1step" if i % 2 else "2step", correct=c, format=f,
                 tokens=(tokens or [50] * len(correct))[i], pass_at_1=float(c), pass_at_k=float(c))
            for i, (c, f) in enumerate(zip(correct, fmt, strict=True))]
    from grpo.evaluation import summarize_records
    return summarize_records(recs, k=6)


def test_compare_uses_paired_tests_and_flags_format_collapse():
    n = 40
    before = _ev([i < 6 for i in range(n)], [i < 30 for i in range(n)])
    after = _ev([i < 20 for i in range(n)], [i < 5 for i in range(n)])
    comp = compare(before, after)
    rows = {r["key"]: r for r in comp["rows"]}
    assert comp["paired"] and rows["acc_overall"]["test"] == "McNemar"
    assert (rows["acc_overall"]["better"], rows["acc_overall"]["worse"]) == (14, 0)
    assert rows["acc_overall"]["verdict"] == "significant"
    assert rows["format"]["verdict"] == "significant" and rows["format"]["delta_pp"] < 0
    assert {"acc_1step", "acc_2step"} <= set(rows)
    text = format_comparison(comp)
    assert "format compliance fell" in text and "correct_gated" in text
    assert "improved accuracy" in comp["verdict"]


def test_compare_without_records_reports_deltas_untested():
    """Run 6's saved results have no per-question records: no significance claimed."""
    before = {"acc_overall": 0.1667, "format": 0.6167, "n": 60, "mean_len": 57.0}
    after = {"acc_overall": 0.4333, "format": 0.2000, "n": 60, "mean_len": 47.0}
    comp = compare(before, after)
    assert not comp["paired"]
    assert all(r["test"] == "none" for r in comp["rows"])
    assert "not computed" in comp["verdict"]
    assert rows_delta(comp, "acc_overall") == pytest.approx(26.66, abs=0.05)


def rows_delta(comp, key):
    return next(r["delta_pp"] for r in comp["rows"] if r["key"] == key)


class _CoinTask(FinancialTask):
    """Correctness depends on the sampled text, so sampled metrics vary with the RNG."""

    def is_correct(self, text, sample):
        return len(text) % 2 == 0


def test_evaluation_seeds_its_own_sampling(policy, cfg):
    """Regression: pass@k used to depend on how much randomness earlier stages used."""
    import torch
    task = _CoinTask(version=1)
    make_trained(policy, scale=1.0)
    torch.manual_seed(1)
    a = evaluate(policy, task, cfg.with_overrides({"evaluation.k": 6}))
    torch.manual_seed(2)
    b = evaluate(policy, task, cfg.with_overrides({"evaluation.k": 6}))
    assert [x["n_correct"] for x in a["records"]] == [x["n_correct"] for x in b["records"]]
    c = evaluate(policy, task, cfg.with_overrides({"evaluation.k": 6, "evaluation.seed": 7}))
    assert [x["n_correct"] for x in c["records"]] != [x["n_correct"] for x in a["records"]]
    d = evaluate(policy, task, cfg.with_overrides({"evaluation.k": 6, "experiment.seed": 7}))
    assert [x["n_correct"] for x in d["records"]] == [x["n_correct"] for x in a["records"]]


def test_evaluation_settings_do_not_depend_on_training_sampling(cfg):
    """Evaluation has its own decoding: changing how training explores must not
    move the yardstick or invalidate cached baselines."""
    from grpo.config import fingerprint_of
    from grpo.experiment import EVAL_KEYS
    fp = fingerprint_of(cfg, EVAL_KEYS)
    assert fingerprint_of(cfg.with_overrides({"sampling.top_p": 0.9}), EVAL_KEYS) == fp
    assert fingerprint_of(cfg.with_overrides({"sampling.temperature": 0.7}), EVAL_KEYS) == fp
    assert fingerprint_of(cfg.with_overrides({"evaluation.decoding.top_p": 0.9}), EVAL_KEYS) != fp


def test_evaluation_generates_with_its_own_decoding(policy, cfg):
    """The greedy and pass@k calls receive evaluation.decoding, not sampling."""
    calls = []
    real = policy.model.generate

    def spy(*args, **kw):
        calls.append(kw)
        return real(*args, **kw)

    policy.model.generate = spy
    c = cfg.with_overrides({"sampling.max_new_tokens": 3, "evaluation.decoding.max_new_tokens": 5,
                            "evaluation.n": 1, "evaluation.k": 2})
    evaluate(policy, TASK, c)
    greedy, sampled = calls
    assert greedy["max_new_tokens"] == sampled["max_new_tokens"] == 5
    assert greedy["do_sample"] is False and greedy["repetition_penalty"] == 1.0
    assert sampled["do_sample"] is True and sampled["top_k"] == 0 and sampled["top_p"] == 1.0


def test_training_seed_does_not_move_the_baseline(cfg):
    """Runs that differ only in their training seed share one base-model evaluation
    (a seed sweep would otherwise re-measure the base model once per seed). The
    model is reloaded per seed instead: the seed draws the LoRA A initialisation."""
    from grpo.config import fingerprint_of
    from grpo.experiment import EVAL_KEYS, MODEL_KEYS
    seeded = cfg.with_overrides({"experiment.seed": 7})
    assert fingerprint_of(seeded, EVAL_KEYS) == fingerprint_of(cfg, EVAL_KEYS)
    assert fingerprint_of(seeded, MODEL_KEYS) != fingerprint_of(cfg, MODEL_KEYS)
    assert fingerprint_of(cfg.with_overrides({"evaluation.seed": 7}), EVAL_KEYS) != \
        fingerprint_of(cfg, EVAL_KEYS)


def test_model_revision_is_part_of_the_evaluation_fingerprint(cfg):
    """An unpinned name can resolve to new weights; a pinned revision must key caches."""
    from grpo.config import fingerprint_of
    from grpo.experiment import EVAL_KEYS
    assert fingerprint_of(cfg.with_overrides({"model.revision": "abc123"}), EVAL_KEYS) != \
        fingerprint_of(cfg, EVAL_KEYS)


def test_model_dtype_is_part_of_the_evaluation_fingerprint(cfg):
    """Precision changes the base model's answers (float16 gave another greedy answer
    than float32 on 3 of 20 questions), so each precision measures its own baseline.
    Before the fix all four shared one label, and a float16 run reused a float32
    baseline: its before/after change mixed training with precision."""
    from grpo.config import fingerprint_of
    from grpo.experiment import EVAL_KEYS
    labels = {d: fingerprint_of(cfg.with_overrides({"model.dtype": d}), EVAL_KEYS)
              for d in ("auto", "float32", "float16", "bfloat16")}
    assert len(set(labels.values())) == 4, labels


def test_evaluation_fingerprint_at_auto_is_unchanged():
    """At "auto", the behaviour from before model.dtype existed, the label is the one
    computed without the setting, so baselines cached earlier stay valid."""
    import hashlib
    import json

    from grpo.config import fingerprint_of, load_config
    from grpo.experiment import EVAL_KEYS
    cfg = load_config("configs/run6.yaml")          # the one config still at "auto"
    assert cfg.model.dtype == "auto" and "model.dtype" in EVAL_KEYS
    d, picked = cfg.to_dict(), {}
    for key in EVAL_KEYS:
        if key != "model.dtype":
            node = d
            for part in key.split("."):
                node = node[part]
            picked[key] = node
    old = hashlib.sha256(json.dumps(picked, sort_keys=True, default=str).encode()).hexdigest()[:12]
    assert fingerprint_of(cfg, EVAL_KEYS) == old


# ---------------------------------------------------------------- primary metric
def _ev_strict(correct, strict, fmt):
    recs = [dict(index=400 + i, subgroup="1step", correct=c, correct_strict=s, format=f,
                 tokens=50) for i, (c, s, f) in enumerate(zip(correct, strict, fmt, strict=True))]
    from grpo.evaluation import summarize_records
    return summarize_records(recs, k=0)


def test_verdict_is_on_strict_accuracy_not_lenient():
    """Run 6's pattern: lenient accuracy rises because the parser fallback credits
    answers that broke the output contract, while strict accuracy does not move.
    The verdict must report the strict (primary) result."""
    n = 40
    before = _ev_strict([i < 6 for i in range(n)], [i < 6 for i in range(n)],
                        [i < 30 for i in range(n)])
    after = _ev_strict([i < 20 for i in range(n)], [i < 6 for i in range(n)],
                       [i < 6 for i in range(n)])
    comp = compare(before, after)
    rows = {r["key"]: r for r in comp["rows"]}
    assert rows["acc_overall"]["verdict"] == "significant"
    assert rows["acc_strict"]["delta_pp"] == 0
    assert rows["acc_strict"]["verdict"] == "not significant"
    assert comp["verdict"].startswith("No significant strict accuracy change")
    # strict first; it is not mistaken for a subgroup
    assert [r["key"] for r in comp["rows"]] == ["acc_strict", "acc_overall", "acc_1step",
                                                "format", "mean_len"]


def test_holm_adjustment():
    # Textbook example: p = 0.01, 0.04, 0.03, 0.005 with m = 4.
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.02, None, 0.9]) == [pytest.approx(0.04), None, pytest.approx(0.9)]
    assert holm([0.04]) == [0.04] and holm([]) == []
    # never smaller than an adjusted p ranked below it, never above 1
    assert holm([0.3, 0.4, 0.6]) == pytest.approx([0.9, 0.9, 0.9])
    assert holm([0.4, 0.5]) == pytest.approx([0.8, 0.8]) and holm([0.6, 0.7]) == [1.0, 1.0]


def test_mean_sd():
    s = mean_sd([0.1, 0.2, 0.3])
    assert s["n"] == 3 and s["mean"] == pytest.approx(0.2) and s["sd"] == pytest.approx(0.1)
    assert (s["min"], s["max"]) == (0.1, 0.3)
    one = mean_sd([0.5])
    assert one["mean"] == 0.5 and one["sd"] != one["sd"]  # nan: one value has no spread


# ---------------------------------------------------------------- resumable evaluation
class _Disconnect(Exception):
    pass


def _resume_cfg(cfg):
    return cfg.with_overrides({"evaluation.n": 7, "evaluation.k": 2, "evaluation.save_every": 2,
                               "evaluation.k_questions": 0})


def _interrupt_evaluation(monkeypatch, policy, task, cfg, path, after_calls):
    real, calls = policy.model.generate, {"n": 0}

    def dying(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > after_calls:
            raise _Disconnect
        return real(*args, **kwargs)
    monkeypatch.setattr(policy.model, "generate", dying)
    with pytest.raises(_Disconnect):
        evaluate(policy, task, cfg, log=lambda *a: None, progress_path=path, fingerprint="fp")
    monkeypatch.undo()


class _ParityTask(FinancialTask):
    """Counts an answer correct when its length is even, so the pass@k counts depend
    on exactly which answers were sampled (the tiny model is never really right)."""

    def is_correct(self, text, sample):
        return len(text) % 2 == 0


def test_interrupted_evaluation_resumes_with_identical_records(tmp_path, monkeypatch, cfg):
    """Killed during question 6 of 7 (progress saved after questions 2 and 4):
    the resumed evaluation restores the RNG and ends with exactly the records,
    including the sampled pass@k counts, of an uninterrupted one."""
    from grpo.testing import tiny_policy
    c, task, policy = _resume_cfg(cfg), _ParityTask(version=1), make_trained(tiny_policy())
    c = c.with_overrides({"evaluation.k": 6})
    ref = evaluate(policy, task, c, log=lambda *a: None)
    assert len({r["n_correct"] for r in ref["records"]}) > 1      # the samples matter
    path = tmp_path / "eval.partial.json"
    _interrupt_evaluation(monkeypatch, policy, task, c, path, after_calls=10)
    assert path.exists()
    logs = []
    out = evaluate(policy, task, c, log=logs.append, progress_path=path, fingerprint="fp")
    assert any("resumed evaluation after question 4/7" in m for m in logs)
    assert out["records"] == ref["records"]
    assert {k: v for k, v in out.items() if k not in ("records", "eval_sec")} == \
        {k: v for k, v in ref.items() if k not in ("records", "eval_sec")}
    assert not path.exists()


def test_evaluation_progress_from_other_settings_is_not_resumed(tmp_path, monkeypatch, cfg):
    from grpo.testing import tiny_policy
    c, task, policy = _resume_cfg(cfg), FinancialTask(version=1), tiny_policy()
    path = tmp_path / "eval.partial.json"
    _interrupt_evaluation(monkeypatch, policy, task, c, path, after_calls=10)
    logs = []
    evaluate(policy, task, c, log=logs.append, progress_path=path, fingerprint="other")
    assert not any("resumed" in m for m in logs)
    path.write_text("{truncated")
    evaluate(policy, task, c, log=logs.append, progress_path=path, fingerprint="fp")
    assert any("unreadable" in m for m in logs)
