import hashlib
import json
import re

import pytest

from grpo.config import TaskConfig
from grpo.data import (
    TASKS,
    TOLERANCE_FLOOR,
    FinancialTask,
    build_task,
    generate,
    verify_answer,
)

# sha256 of the 500-question dataset produced by the ORIGINAL generator (seed 42),
# recorded before the refactor. Version 1 must reproduce it exactly.
LEGACY_SHA256 = "2819fdd7209f1e04f34c1e59c82ad351a0e3f565d6bec2aad480f45c41b86435"


def _implied(s):
    """The answer computed from the numbers the question actually shows."""
    c = s["context"]
    if s["qtype"] == "growth":
        new, old = [float(x) for x in re.findall(r"\$(-?\d+(?:\.\d+)?)B", c)]
        return (new - old) / old * 100
    if s["qtype"] == "margin":
        rev, profit = [float(x) for x in re.findall(r"\$(-?\d+(?:\.\d+)?)B", c)]
        return profit / rev * 100
    if s["qtype"] == "projection":
        cur = float(re.findall(r"\$(\d+(?:\.\d+)?)B", c)[0])
        return cur * (1 + float(re.findall(r"(\d+)% annual", c)[0]) / 100)
    return sum(float(x) for x in re.findall(r"=\$(\d+(?:\.\d+)?)B", c))


def _inconsistent(samples, mode="absolute"):
    """Labels the shown numbers do not give, within the tolerance of ``mode``. The
    version 1 counts in the docs were measured with Run 6's absolute rule."""
    return [i for i, s in enumerate(samples)
            if not verify_answer(_implied(s), s["answer"], s["answer_type"], mode=mode)]


def test_version1_reproduces_the_original_dataset_exactly():
    blob = json.dumps(generate(500, 42, version=1), sort_keys=True)
    assert hashlib.sha256(blob.encode()).hexdigest() == LEGACY_SHA256


def test_version1_label_bug_is_documented_precisely():
    v1 = generate(500, 42, version=1)
    bad = _inconsistent(v1)
    assert all(v1[i]["qtype"] == "growth" for i in bad)
    assert len([i for i in bad if i < 400]) == 63
    assert len([i for i in bad if 400 <= i < 460]) == 11
    assert v1[412]["answer"] == 17.0 and "$1.2B, compared to $1.0B" in v1[412]["context"]


def test_version2_asks_the_same_questions_with_consistent_labels():
    v1, v2 = generate(500, 42, version=1), generate(500, 42, version=2)
    assert [(s["context"], s["question"], s["qtype"]) for s in v1] == \
        [(s["context"], s["question"], s["qtype"]) for s in v2]
    assert _inconsistent(v2) == [] and _inconsistent(v2, "relative") == []
    assert v2[412]["answer"] == 20.0


def test_dataset_is_deterministic_and_covers_all_archetypes():
    a = FinancialTask(size=500, seed=42)
    assert a.samples == FinancialTask(size=500, seed=42).samples
    assert {s["qtype"] for s in a.samples} == {"growth", "margin", "comparison", "projection"}
    assert {a.subgroup(s) for s in a.samples} == {"1step", "2step"}


def test_unknown_version_rejected():
    with pytest.raises(ValueError):
        generate(5, 42, version=3)


def test_verify_answer_relative_tolerance_and_safety():
    assert verify_answer(21.2, 21.1, "percentage") == 1.0        # 0.47% off
    assert verify_answer(21.3, 21.1, "percentage") == 0.0        # 0.95% off
    assert verify_answer(5.088, 5.09, "dollar") == 1.0           # probe A4, right arithmetic
    assert verify_answer(5.184, 5.09, "dollar") == 0.0           # probe A4, 4.8 x 1.08
    assert verify_answer(0.04, 0.0, "percentage") == 1.0         # the floor near zero
    assert verify_answer(0.06, 0.0, "percentage") == 0.0
    assert verify_answer(-12.0, -12.05, "percentage") == 1.0     # sign-safe
    assert verify_answer(12.05, -12.05, "percentage") == 0.0
    assert verify_answer(80.4, 80, "integer") == 1.0
    for bad in [None, "abc", float("nan"), float("inf")]:
        assert verify_answer(bad, 5.0, "dollar") == 0.0
    assert verify_answer(5.0, None, "dollar") == 0.0
    with pytest.raises(ValueError):
        verify_answer(5.0, 5.0, "dollar", mode="loose")


def test_verify_answer_absolute_mode_is_the_run6_rule():
    assert verify_answer(21.3, 21.1, "percentage", mode="absolute") == 1.0
    assert verify_answer(21.7, 21.1, "percentage", mode="absolute") == 0.0
    assert verify_answer(8.45, 8.4, "dollar", mode="absolute") == 1.0
    assert verify_answer(5.184, 5.09, "dollar", mode="absolute") == 1.0   # the A4 credit


def test_tolerance_settings_reach_the_task():
    s = {"answer": 5.09, "answer_type": "dollar"}
    assert not FinancialTask(size=10, train_pool=8).verify(5.184, s)
    assert FinancialTask(size=10, train_pool=8, tolerance_mode="absolute").verify(5.184, s)
    assert FinancialTask(size=10, train_pool=8, rel_tolerance=0.02).verify(5.184, s)
    assert not FinancialTask(size=10, train_pool=8, tolerance_mode="absolute",
                             tolerance={"dollar": 0.01}).verify(5.184, s)
    zero = {"answer": 0.0, "answer_type": "percentage"}
    assert FinancialTask(size=10, train_pool=8, tolerance={"percentage": 0.2}).verify(0.15, zero)
    with pytest.raises(ValueError):
        FinancialTask(size=10, train_pool=8, tolerance_mode="loose")


def test_configs_choose_how_answers_are_checked():
    """base.yaml checks answers with the relative tolerance and the strict format;
    run6.yaml keeps Run 6's rules for both."""
    from grpo.config import load_config
    base = build_task(load_config("configs/base.yaml").task)
    run6 = build_task(load_config("configs/run6.yaml").task)
    a4 = {"answer": 5.09, "answer_type": "dollar"}
    assert not base.verify(5.184, a4) and run6.verify(5.184, a4)
    tag_only = "The Answer: is 7 then 8"
    assert not base.follows_format(tag_only) and run6.follows_format(tag_only)
    assert base.parse("Answer: $1,234.50") == 1234.5 and run6.parse("Answer: $1,234.50") == 1.0


# (text, strict format, Run 6 tag check)
FORMAT_CASES = [
    ("Growth = 25%\nAnswer: 25", True, True),
    ("Answer: $8.7", True, True),
    ("Answer: 23%", True, True),
    ("Answer: -12.5", True, True),
    ("Answer: \u221212.5", True, True),               # Unicode minus
    ("Answer: $1,234.50", True, True),
    ("Answer: 5\nAnswer: 7.5", True, True),
    ("Final Answer: 37", True, True),               # contains the contract
    ("The Answer: is 7 then 8", False, True),       # tag, but no number after it
    ("Answer: eight point seven", False, True),
    ("**Answer:** 25", False, True),                # markdown between tag and number
    ("Answer:", False, True),
    ("Final answer: 8.7", False, False),            # Run 6's learned style: no tag
    ("answer: 8.7", False, False),
    ("8.7", False, False),
]


@pytest.mark.parametrize("text,strict,tag", FORMAT_CASES)
def test_format_check_agrees_with_the_strict_parser(text, strict, tag):
    t = FinancialTask(size=10, train_pool=8)
    legacy = FinancialTask(size=10, train_pool=8, strict_format=False)
    assert t.follows_format(text) is strict
    assert t.follows_format(text) is (t.parse(text, strict=True) is not None)
    assert legacy.follows_format(text) is tag


def _slips(s):
    """Wrong arithmetic a model plausibly makes on each template."""
    c, q, exact = s["context"], s["qtype"], _implied(s)
    out = [exact * 1.01, exact * 0.99]                           # any answer 1% off
    if q == "projection":                                        # A4: the rate off by a point
        cur = float(re.findall(r"\$(\d+(?:\.\d+)?)B", c)[0])
        pct = float(re.findall(r"(\d+)% annual", c)[0])
        out += [cur * (1 + (pct + d) / 100) for d in (-2, -1, 1, 2)]
    if q == "margin":
        out += [exact + 0.3, exact - 0.3]
    if q == "comparison":
        out += [exact + 0.1001, exact - 0.1001]
    return out


def test_relative_tolerance_absorbs_rounding_but_not_arithmetic():
    """Measured on base.yaml's 650 questions (tools/tolerance_study.py prints the
    full table). Correct answers, exact or rounded to two decimals, always pass;
    plausible slips almost never do. Run 6's absolute rule credited 99% of
    projections computed with a growth rate one point off."""
    rel = FinancialTask(size=650, train_pool=400)
    absolute = FinancialTask(size=650, train_pool=400, tolerance_mode="absolute")
    for s in rel.samples:
        assert rel.verify(_implied(s), s) and rel.verify(round(_implied(s), 2), s)
    slips = [(p, s) for s in rel.samples for p in _slips(s)]
    accepted = [(p, s) for p, s in slips if rel.verify(p, s)]
    # The only slips accepted lie within the 0.05-point floor (a 1% miss on a growth
    # rate below about 5%), where a slip is as close as rounding to one decimal.
    assert len(accepted) / len(slips) < 0.02
    assert all(abs(p - s["answer"]) <= TOLERANCE_FLOOR["percentage"] + 1e-9
               for p, s in accepted)
    assert sum(absolute.verify(p, s) for p, s in slips) / len(slips) > 0.5
    proj = [s for s in rel.samples if s["qtype"] == "projection"]
    one_pt = [(_slips(s)[4], s) for s in proj]                  # rate one point too high
    assert not any(rel.verify(p, s) for p, s in one_pt)
    assert sum(absolute.verify(p, s) for p, s in one_pt) / len(one_pt) > 0.95


def test_schedule_matches_the_original_and_stays_in_the_pool():
    t = FinancialTask(size=500, train_pool=400)
    s = t.schedule(60, 1234)
    assert s[:5] == [303, 211, 294, 53, 204] and s == t.schedule(60, 1234)
    assert all(0 <= i < 400 for i in s) and len(set(s)) == 56


def test_eval_indices_are_the_first_held_out_questions_without_dedup():
    """Run 6's test set: the first 60 held-out questions, repeats included."""
    t = FinancialTask(size=500, train_pool=400, version=1, dedup_eval=False)
    assert t.eval_indices(60) == list(range(400, 460))
    with pytest.raises(ValueError):
        t.eval_indices(101)


def test_held_out_questions_never_repeat_a_training_question():
    """Regression: 7 of Run 6's 60 test questions repeated a training question word
    for word (2 of them were trained on in Run 6's schedule)."""
    t = FinancialTask(size=650, train_pool=400)
    train = {t.question_key(t[i]) for i in range(400)}
    held = t.heldout_indices()
    keys = [t.question_key(t[i]) for i in held]
    assert not set(keys) & train and len(set(keys)) == len(keys)
    run6 = FinancialTask(size=500, train_pool=400, version=1)
    assert sorted(set(range(400, 460)) - set(run6.heldout_indices())) == \
        [408, 415, 420, 433, 450, 452, 456]
    assert len(held) >= 200                    # base.yaml evaluates 200 questions
    with pytest.raises(ValueError, match="repeats of training questions"):
        t.eval_indices(len(held) + 1)


def test_strict_accuracy_requires_the_answer_contract():
    t = FinancialTask(size=10, train_pool=8)
    s = dict(t[0], answer=8.7, answer_type="dollar")
    assert t.is_correct("Final answer: 8.7", s) and not t.is_correct_strict("Final answer: 8.7", s)
    assert t.is_correct_strict("Answer: 8.7", s)


def test_task_registry_and_builder():
    assert "financial" in TASKS
    t = build_task(TaskConfig(version=1, size=50, train_pool=40))
    assert isinstance(t, FinancialTask) and len(t) == 50 and t.version == 1


def test_probes_are_well_formed():
    probes = FinancialTask(size=10, train_pool=8).probes()
    assert len(probes) == 15 and len({p["id"] for p in probes}) == 15
    assert all("question" in p and "expect" in p for p in probes)


def test_parse_strict_and_fallback():
    t = FinancialTask(size=10, train_pool=8)
    assert t.parse("Final answer: 8.7") == 8.7
    assert t.parse("Final answer: 8.7", strict=True) is None
    assert t.follows_format("Answer: 3") and not t.follows_format("answer: 3")
