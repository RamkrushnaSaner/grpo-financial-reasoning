"""The statistics that decide which held-out score measures training most steadily."""
import numpy as np
import pytest

from grpo.stats import paired_change, question_scores, stability


def rec(i, greedy, draws=None):
    r = dict(index=i, correct_strict=greedy)
    if draws is not None:
        r["samples_strict"] = list(draws)
    return r


def test_question_scores_per_metric_and_sample_count():
    records = [rec(0, True, [1, 0, 1, 1]), rec(1, False, [0, 0, 1, 0]), rec(2, True)]
    assert question_scores(records, "greedy_strict") == {0: 1.0, 1: 0.0, 2: 1.0}
    assert question_scores(records, "sampled_strict") == {0: 0.75, 1: 0.25}   # 2: no samples
    assert question_scores(records, "sampled_strict", k=2) == {0: 0.5, 1: 0.0}
    with pytest.raises(ValueError, match="has 4 samples, not 8"):
        question_scores(records, "sampled_strict", k=8)
    with pytest.raises(ValueError, match="unknown metric"):
        question_scores(records, "lenient")


def test_paired_change_is_the_mean_per_question_change_with_its_standard_error():
    before = [rec(i, False, [0, 0, 0, 0]) for i in range(4)]
    after = [rec(0, True, [1, 1, 0, 0]), rec(1, False, [1, 0, 0, 0]),
             rec(2, True, [1, 1, 1, 1]), rec(3, False, [0, 0, 0, 0])]
    g = paired_change(before, after, "greedy_strict")
    d = np.array([1.0, 0.0, 1.0, 0.0])
    assert g["mean"] == 0.5 and g["n"] == 4
    assert g["se"] == pytest.approx(d.std(ddof=1) / 2) and g["z"] == pytest.approx(0.5 / g["se"])
    s = paired_change(before, after, "sampled_strict")
    assert s["mean"] == pytest.approx(np.mean([0.5, 0.25, 1.0, 0.0]))


def test_stability_summarises_seeds_against_their_shared_base():
    base = [rec(i, False, [0, 0]) for i in range(10)]
    runs = [[rec(i, i < n, [1, 0] if i < n else [0, 0]) for i in range(10)] for n in (2, 3, 4)]
    out = stability(base, runs, "greedy_strict")
    assert [r["mean"] for r in out["runs"]] == pytest.approx([0.2, 0.3, 0.4])
    assert out["mean_change"] == pytest.approx(0.3)
    assert out["sd_change"] == pytest.approx(0.1)
    assert out["signal_to_noise"] == pytest.approx(3.0)
    sampled = stability(base, runs, "sampled_strict")
    assert sampled["mean_change"] == pytest.approx(0.15)        # half of each greedy gain
