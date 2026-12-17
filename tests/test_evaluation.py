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
    """At the values that reproduce the evaluation from before ``model.dtype`` and
    ``evaluation.batch_size`` existed ("auto", 1), the label is the one computed from
    the original key list, so baselines cached earlier stay valid."""
    import hashlib
    import json

    from grpo.config import fingerprint_of, load_config
    from grpo.experiment import EVAL_KEYS
    original = ("model.loader", "model.name", "model.revision", "model.load_in_4bit", "task",
                "evaluation.decoding", "evaluation.n", "evaluation.k",
                "evaluation.k_questions", "evaluation.seed")
    cfg = load_config("configs/run6.yaml")          # the one config still at "auto" and 1
    assert (cfg.model.dtype, cfg.evaluation.batch_size) == ("auto", 1)
    assert set(original) < set(EVAL_KEYS)
    d, picked = cfg.to_dict(), {}
    for key in original:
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


# ---------------------------------------------------------------- batched evaluation
GREEDY_FIELDS = ("index", "subgroup", "correct", "correct_strict", "format", "tokens", "text")


class _StrictParityTask(_ParityTask):
    """Also strict-correct when the length is a multiple of 3, so lenient and strict
    sample counts differ and both depend on which answers were sampled."""

    def is_correct_strict(self, text, sample):
        return len(text) % 3 == 0


def test_batched_evaluation_gives_the_greedy_records_of_one_at_a_time(cfg):
    """Greedy answers generated in batches (including a last, partial batch and a batch
    larger than the evaluation) are exactly those of the original one-question-per-call
    evaluation. Samples are batched too, so they are another draw: same fields, same
    number per question."""
    from grpo.testing import tiny_policy
    c = cfg.with_overrides({"evaluation.n": 12, "evaluation.k": 3, "evaluation.k_questions": 6})
    task, policy = _StrictParityTask(version=1), make_trained(tiny_policy())
    ref = evaluate(policy, task, c, log=lambda *a: None)
    assert len({r["n_correct"] for r in ref["records"] if "n_correct" in r}) > 1
    for bs in (2, 5, 12, 20):
        out = evaluate(policy, task, c.with_overrides({"evaluation.batch_size": bs}),
                       log=lambda *a: None)
        assert [{f: r[f] for f in GREEDY_FIELDS} for r in out["records"]] == \
            [{f: r[f] for f in GREEDY_FIELDS} for r in ref["records"]], bs
        for key in ("acc_strict", "acc_overall", "format", "mean_len", "n", "n_sampled"):
            assert out[key] == ref[key], (bs, key)
        assert [len(r.get("samples_strict", [])) for r in out["records"]] == [3] * 6 + [0] * 6


def test_batched_samples_come_from_the_same_distribution(cfg):
    """Over many samples, batched sampling and one-question-per-call sampling give the
    same rates, lenient and strict (the tiny model's answers have known, varied odds)."""
    from grpo.testing import tiny_policy
    c = cfg.with_overrides({"evaluation.n": 8, "evaluation.k": 60, "evaluation.k_questions": 0})
    task, policy = _StrictParityTask(version=1), make_trained(tiny_policy())
    one = evaluate(policy, task, c, log=lambda *a: None)
    batched = evaluate(policy, task, c.with_overrides({"evaluation.batch_size": 240}),
                       log=lambda *a: None)
    for key in ("pass@1", "pass@1_strict"):
        assert 0.05 < one[key] < 0.95                      # rates with room to differ
        assert abs(one[key] - batched[key]) < 0.06, key   # 480 samples each: sd ~0.03
    assert [r["n_correct"] for r in one["records"]] != [r["n_correct"] for r in batched["records"]]


def test_batched_sampling_is_reproducible(cfg):
    from grpo.testing import tiny_policy
    c = cfg.with_overrides({"evaluation.n": 9, "evaluation.k": 4, "evaluation.k_questions": 0,
                            "evaluation.batch_size": 8})
    task, policy = _StrictParityTask(version=1), make_trained(tiny_policy())
    a = evaluate(policy, task, c, log=lambda *a: None)
    b = evaluate(policy, task, c, log=lambda *a: None)
    assert a["records"] == b["records"]


def test_sample_stats_counts_lenient_and_strict_answers():
    from grpo.evaluation.heldout import sample_stats

    class Task:
        def is_correct(self, text, sample):
            return text.startswith("ok")

        def is_correct_strict(self, text, sample):
            return text == "ok strict"
    out = sample_stats(Task(), {}, ["ok strict", "ok", "no", "ok strict"])
    assert (out["n_correct"], out["n_correct_strict"]) == (3, 2)
    assert out["samples_strict"] == [1, 0, 0, 1]
    assert (out["pass_at_1"], out["pass_at_1_strict"]) == (0.75, 0.5)
    assert (out["pass_at_k"], out["pass_at_k_strict"]) == (1.0, 1.0)


def test_batched_evaluation_resumes_with_identical_records(tmp_path, monkeypatch, cfg):
    """Batches of 3 over 7 questions, progress every 2: saved only at batch ends (after
    questions 3 and 6), so the evaluation killed in the last batch resumes after 6 and
    ends with the records of an uninterrupted one."""
    from grpo.testing import tiny_policy
    c = _resume_cfg(cfg).with_overrides({"evaluation.k": 6, "evaluation.batch_size": 3})
    task, policy = _ParityTask(version=1), make_trained(tiny_policy())
    ref = evaluate(policy, task, c, log=lambda *a: None)
    path = tmp_path / "eval.partial.json"
    # per batch of 3: one greedy call and 3 sampling calls; the 9th call is in batch 3
    _interrupt_evaluation(monkeypatch, policy, task, c, path, after_calls=8)
    import json
    assert len(json.loads(path.read_text())["records"]) == 6
    logs = []
    out = evaluate(policy, task, c, log=logs.append, progress_path=path, fingerprint="fp")
    assert any("resumed evaluation after question 6/7" in m for m in logs)
    assert out["records"] == ref["records"]
    assert out["records"] == evaluate(policy, task, _resume_cfg(cfg).with_overrides(
        {"evaluation.k": 6}), log=lambda *a: None)["records"]


def test_greedy_answers_left_pads_masks_and_cuts_at_each_stop():
    """Several prompts go to ``generate`` left-padded with a mask over the prompt
    tokens only; each answer is its tokens up to and including its first stop token,
    not the padding generate appends after it, nor the prompt padding."""
    from types import SimpleNamespace

    import torch

    from grpo.evaluation.heldout import greedy_answers
    from grpo.testing import FakeTokenizer
    seen = {}

    def generate(ids, attention_mask=None, pad_token_id=None, **kw):
        seen.update(ids=ids.clone(), mask=attention_mask.clone(), pad=pad_token_id)
        gen = torch.tensor([[5, 6, 1, 0, 0],       # "23", stopped (3 tokens with the stop)
                            [7, 8, 9, 10, 11]])    # "45678", ran to max_new_tokens
        return torch.cat([ids, gen], 1)
    policy = SimpleNamespace(tokenizer=FakeTokenizer(), model=SimpleNamespace(generate=generate),
                             stop_token_ids=lambda: [1])
    prompts = [torch.tensor([[2, 3]]), torch.tensor([[4, 5, 6, 7]])]
    assert greedy_answers(policy, prompts, {}) == [("23", 3), ("45678", 5)]
    assert seen["ids"].tolist() == [[0, 0, 2, 3], [4, 5, 6, 7]] and seen["pad"] == 0
    assert seen["mask"].tolist() == [[0, 0, 1, 1], [1, 1, 1, 1]]


def test_evaluate_model_scores_the_saved_adapter_not_the_base(tmp_path, cfg):
    """``grpo evaluate --run-dir`` evaluates the adapter saved there: its records are the
    trained policy's, which differ from the base model's."""
    from grpo.data import build_task
    from grpo.experiment import evaluate_model
    from grpo.testing import tiny_policy
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    trained = make_trained(tiny_policy(), scale=2.0)
    trained.save_adapter(str(run_dir / "adapter.pt"))
    c = cfg.with_overrides({"evaluation.n": 12, "evaluation.k": 0})
    task = build_task(c.task)
    expected = evaluate(trained, task, c, log=lambda *a: None)["records"]
    base = evaluate(tiny_policy(), task, c, log=lambda *a: None)["records"]
    assert [r["text"] for r in expected] != [r["text"] for r in base]    # the adapter matters
    got = evaluate_model(c, run_dir=run_dir, out=tmp_path / "ev.json", log=lambda *a: None)
    assert got["records"] == expected


def test_batch_size_is_validated_and_part_of_the_evaluation_fingerprint(cfg):
    from grpo.config import ConfigError, fingerprint_of
    from grpo.experiment import EVAL_KEYS
    with pytest.raises(ConfigError, match="batch_size"):
        cfg.with_overrides({"evaluation.batch_size": 0})
    labels = {fingerprint_of(cfg.with_overrides({"evaluation.batch_size": b}), EVAL_KEYS)
              for b in (1, 8, 32)}
    assert len(labels) == 3


def test_batching_is_refused_with_a_repetition_penalty(cfg):
    """A repetition penalty counts every token of the row, the left padding included,
    so batched answers could differ from one-at-a-time ones; batching needs it off."""
    from grpo.config import ConfigError, load_config
    for penalty in ({"evaluation.decoding.repetition_penalty": 1.1},
                    {"evaluation.decoding.inherit_model_defaults": True}):
        with pytest.raises(ConfigError, match="repetition"):
            cfg.with_overrides({"evaluation.batch_size": 8, **penalty})
        cfg.with_overrides({"evaluation.batch_size": 1, **penalty})     # one at a time: fine
    assert load_config("configs/base.yaml").evaluation.batch_size == 64
    assert load_config("configs/run6.yaml").evaluation.batch_size == 1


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


def test_answer_agreement_counts_identical_answers_and_names_the_others():
    from grpo.stats import answer_agreement

    def rec(i, text, tokens, strict):
        return dict(index=i, text=text, tokens=tokens, correct_strict=strict)
    ref = [rec(0, "Answer: 1", 3, True), rec(1, "Answer: 2", 3, False), rec(2, "x", 9, False)]
    new = [rec(0, "Answer: 1", 3, True), rec(1, "Answer: 3", 3, True), rec(2, "x", 9, False)]
    out = answer_agreement(ref, new)
    assert (out["n"], out["same_text"], out["same_tokens"], out["same_strict"]) == (3, 2, 3, 2)
    assert out["differing_questions"] == [1]
    assert (out["strict_reference"], out["strict"]) == (pytest.approx(1 / 3), pytest.approx(2 / 3))
    with pytest.raises(ValueError, match="different questions"):
        answer_agreement(ref, new[::-1])


def test_sampled_answers_groups_k_draws_per_prompt():
    """Each left-padded prompt row is repeated k times, prompt by prompt, and the k
    answers that come back for a prompt are the ones generated from its rows."""
    from types import SimpleNamespace

    import torch

    from grpo.evaluation.heldout import sampled_answers
    from grpo.testing import FakeTokenizer
    seen = {}

    def generate(ids, attention_mask=None, pad_token_id=None, **kw):
        seen.update(ids=ids.clone(), mask=attention_mask.clone())
        gen = torch.tensor([[5 + i, 1, 0] for i in range(ids.shape[0])])   # row i says str(i)
        return torch.cat([ids, gen], 1)
    policy = SimpleNamespace(tokenizer=FakeTokenizer(), model=SimpleNamespace(generate=generate),
                             stop_token_ids=lambda: [1])
    prompts = [torch.tensor([[2, 3]]), torch.tensor([[4, 5, 6, 7]])]
    assert sampled_answers(policy, prompts, 2, {}) == [["2", "3"], ["4", "5"]]
    assert seen["ids"].tolist() == [[0, 0, 2, 3], [0, 0, 2, 3], [4, 5, 6, 7], [4, 5, 6, 7]]
    assert seen["mask"].tolist() == [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]]


def test_batched_sampling_has_its_own_evaluation_label(cfg):
    """Batched samples are another draw, so an evaluation that samples in batches never
    reuses one cached from one-question-per-call sampling; without sampling, or one at a
    time, the label is the plain one."""
    from grpo.config import fingerprint_of
    from grpo.experiment import EVAL_KEYS, eval_fingerprint
    for k, bs, own in ((6, 8, True), (6, 1, False), (0, 8, False)):
        c = cfg.with_overrides({"evaluation.k": k, "evaluation.batch_size": bs})
        assert (eval_fingerprint(c) != fingerprint_of(c, EVAL_KEYS)) is own, (k, bs)


def test_comparison_reports_sampled_strict_accuracy_paired():
    from grpo.evaluation.heldout import summarize_records
    from grpo.evaluation.report import compare

    def ev(p1s):
        recs = [dict(index=i, subgroup="1-step", correct=True, correct_strict=True, format=True,
                     tokens=10, text="", n_correct=1, pass_at_1=0.5, pass_at_k=1.0,
                     n_correct_strict=round(p * 4), pass_at_1_strict=p, pass_at_k_strict=1.0,
                     samples_strict=[1] * round(p * 4) + [0] * (4 - round(p * 4)))
                for i, p in enumerate(p1s)]
        return summarize_records(recs, k=4)
    before = ev([0.25] * 30)
    after = ev([0.75] * 25 + [0.5] * 5)
    assert (before["pass@1_strict"], after["pass@1_strict"]) == (0.25, pytest.approx(0.7083333))
    comp = compare(before, after)
    assert [r["key"] for r in comp["rows"]][:2] == ["pass@1_strict", "acc_strict"]  # primary first
    row = comp["rows"][0]
    assert row["label"] == "Sampled strict accuracy (primary)" and row["test"] == "paired z"
    assert row["delta_pp"] == pytest.approx(45.833, abs=1e-3) and row["verdict"] == "significant"
    assert row["ci_low"] < row["delta_pp"] < row["ci_high"] and row["p_value"] < 1e-6
    assert comp["rows"][1]["label"] == "Greedy strict accuracy"          # no longer primary
    assert comp["verdict"].startswith("GRPO improved sampled strict accuracy by +45.8 pp")
    assert "paired z-test over 30 questions" in comp["verdict"]
    text = format_comparison(comp)
    assert "PRIMARY METRIC: sampled strict accuracy" in text
    line = next(ln for ln in text.splitlines() if ln.startswith(" Sampled strict accuracy"))
    assert "70.8%" in line and "p=" in line and "95% CI [" in line and "significant" in line
    # no change: the verdict says so, on the sampled score
    flat = compare(before, ev([0.25] * 29 + [0.5]))
    assert flat["verdict"].startswith("No significant sampled strict accuracy change")


def test_paired_mean_test_matches_the_normal_approximation():
    import math

    from grpo.stats import paired_mean_test
    before, after = [0.0, 0.25, 0.5, 0.25], [0.5, 0.25, 1.0, 0.5]
    t = paired_mean_test(before, after)
    d = [0.5, 0.0, 0.5, 0.25]
    se = (sum((x - 0.3125) ** 2 for x in d) / 3) ** 0.5 / 2
    assert t["mean"] == pytest.approx(0.3125) and t["se"] == pytest.approx(se)
    assert t["p_value"] == pytest.approx(math.erfc(0.3125 / se / math.sqrt(2)))
    assert t["ci_low"] == pytest.approx(0.3125 - 1.96 * se) and t["n"] == 4
    assert paired_mean_test([0.5, 0.5], [0.5, 0.5])["p_value"] == 1.0
    with pytest.raises(ValueError):
        paired_mean_test([0.1], [0.2])


@pytest.mark.parametrize("t, df, upper", [
    (2.776445, 4, 0.025000002691046),       # the 97.5% points of t tables
    (4.302653, 2, 0.024999997091102),
    (12.7062, 1, 0.025000009280355),
    (2.0, 3.5, 0.063069261287957),          # Welch's degrees of freedom are fractional
    (-1.3, 2.7, 0.853273678148077),
    (30.0, 2, 0.000554631340980),
    (0.4, 40.5, 0.345629258253029),
    (0.0, 5, 0.5),
])
def test_t_distribution_tail_matches_reference_values(t, df, upper):
    from grpo.stats import t_sf
    assert t_sf(t, df) == pytest.approx(upper, rel=1e-9)   # reference: scipy.stats.t.sf


def test_t_quantile_inverts_the_tail():
    from grpo.stats import t_quantile, t_sf
    assert t_quantile(0.975, 2) == pytest.approx(4.302652729749462, rel=1e-9)
    assert t_quantile(0.01, 7) == pytest.approx(-2.997951566868529, rel=1e-9)
    for p, df in ((0.9, 3.73), (0.2, 1.5), (0.999, 30)):
        assert 1 - t_sf(t_quantile(p, df), df) == pytest.approx(p, abs=1e-10)
    with pytest.raises(ValueError):
        t_quantile(1.0, 3)


def test_welch_test_matches_the_reference_implementation():
    from grpo.stats import welch_test
    one_per_update = [48.125, 46.875, 44.25]
    # reference: scipy.stats.ttest_ind(candidate, reference, equal_var=False)
    w = welch_test(one_per_update, [53.1875, 52.0, 54.5])
    assert w["diff"] == pytest.approx(6.8125)
    assert w["t"] == pytest.approx(5.042718818223664, rel=1e-9)
    assert w["df"] == pytest.approx(3.37881148821034, rel=1e-9)
    assert w["p_value"] == pytest.approx(0.011226058719818, rel=1e-8)
    assert (w["ci_low"], w["ci_high"]) == pytest.approx((2.773381044792182, 10.851618955207819))
    w = welch_test(one_per_update, [53.1875, 47.0, 51.0])
    assert w["p_value"] == pytest.approx(0.149861869564777, rel=1e-8)
    assert w["df"] == pytest.approx(3.3725520369402457, rel=1e-9)
    assert welch_test(one_per_update, [53.1875, 47.0, 51.0])["n_candidate"] == 3
    # the sign follows candidate - reference
    assert welch_test([53.1875, 47.0, 51.0], one_per_update)["t"] == pytest.approx(-w["t"])
    assert welch_test([1.0, 1.0], [1.0, 1.0])["p_value"] == 1.0
    assert welch_test([1.0, 1.0], [2.0, 2.0])["p_value"] == 0.0
    with pytest.raises(ValueError):
        welch_test([1.0], [1.0, 2.0])
