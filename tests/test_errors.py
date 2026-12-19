"""grpo.evaluation.errors: every wrong answer gets the cause that produced it."""
import json

import pytest

from grpo.data.financial import FinancialTask
from grpo.evaluation.errors import (
    WRONG_FORMULAS,
    arithmetic_slips,
    classify,
    format_table,
    question_numbers,
    wrong_answers,
)

TASK = FinancialTask(size=650)
RIGHT = {"growth": lambda new, old: (new - old) / old * 100,
         "margin": lambda rev, profit: profit / rev * 100,
         "comparison": lambda q1, q2, q3: q1 + q2 + q3,
         "projection": lambda cur, pct: cur * (1 + pct / 100)}


def test_the_numbers_of_every_question_are_read_and_give_its_label():
    """The parser reads the numbers of all 650 questions, and the right formula on them
    gives the label: so the wrong formulas are computed on the right numbers."""
    for s in TASK.samples:
        nums = question_numbers(s)
        assert nums, s["context"]
        assert RIGHT[s["qtype"]](**nums) == pytest.approx(s["answer"], abs=0.006)
    assert {s["qtype"] for s in TASK.samples} == set(WRONG_FORMULAS)


@pytest.mark.parametrize("qtype", sorted(WRONG_FORMULAS))
def test_each_wrong_formula_is_recognised(qtype):
    found = 0
    for s in (x for x in TASK.samples if x["qtype"] == qtype):
        nums = question_numbers(s)
        values = {n: f(**nums) for n, f in WRONG_FORMULAS[qtype].items()}
        for name, v in values.items():
            # a value that coincides with the label or with another formula is ambiguous
            others = [w for n, w in values.items() if n != name]
            if abs(v - s["answer"]) <= 0.02 * abs(s["answer"]) or any(
                    abs(v - w) <= 0.02 * max(abs(w), 1e-9) for w in others):
                continue
            cause, _ = classify(s, f"Answer: {v:.4f}", round(v, 4))
            assert cause == f"formula: {name}", (s["context"], name, v, cause)
            found += 1
    assert found >= 5 * len(WRONG_FORMULAS[qtype])


GROWTH = dict(qtype="growth", answer=20.0, answer_type="percentage",
              context="In Q3 2024, the company reported revenue of $1.2B, compared to $1.0B "
                      "in Q3 2023.")


@pytest.mark.parametrize("text, pred, cause", [
    ("The growth is high.", None, "no answer"),
    ("Answer: 16.67", 16.67, "formula: divides by the new revenue"),
    ("Answer: 0.2", 0.2, "formula: a fraction, not percent"),       # before "scale"
    ("Answer: 25", 25.0, "formula: the worked example's answer"),
    ("Answer: -20", -20.0, "sign"),
    ("Answer: 2000", 2000.0, "scale"),
    ("(1.2 - 1.0) / 1.0 = 0.3 = 30%\nAnswer: 30", 30.0, "arithmetic slip"),
    ("Answer: 20.3", 20.3, "near miss"),
    ("(1.2 - 1.0) / 1.0 = 0.2 = 20%\nAnswer: 77", 77.0, "other"),
])
def test_the_causes_and_their_order(text, pred, cause):
    assert classify(GROWTH, text, pred)[0] == cause


def test_a_slip_names_the_calculation():
    assert classify(GROWTH, "(1.2 - 1.0) / 1.0 = 0.3\nAnswer: 30", 30.0) == (
        "arithmetic slip", "(1.2 - 1.0) / 1.0 = 0.3 (is 0.2)")


def test_written_calculations_are_checked():
    assert arithmetic_slips("Growth = (2.0 - 1.6) / 1.6 = 0.4 / 1.6 = 0.25 = 25%\nAnswer: 25") == []
    assert arithmetic_slips("(1.2 - 1.0) / 1.0 = 0.3") == ["(1.2 - 1.0) / 1.0 = 0.3 (is 0.2)"]
    assert arithmetic_slips("$1.2B + $3.4B + $2.1B = $6.9B") == ["1.2 + 3.4 + 2.1 = 6.9 (is 6.7)"]
    assert arithmetic_slips("4.0 × 1.15 = 4.7") == ["4.0 * 1.15 = 4.7 (is 4.6)"]
    assert arithmetic_slips("Step 1: 3.4 + 2.1 = 5.5. Step 2: 5.5 + 1.2 = 6.8") == [
        "5.5 + 1.2 = 6.8 (is 6.7)"]
    # percent conversions, restated numbers and labels are not calculations
    assert arithmetic_slips("1.2 / 5.0 * 100 = 24%") == []
    assert arithmetic_slips("0.24 = 24%\nQ1 = 1.2, Q2 = 3.4\nQ1 + Q2 + Q3 = 6.7") == []
    assert arithmetic_slips("1,234.5 + 1.5 = 1,236") == []


def test_wrong_answers_counts_and_records_each_wrong_answer():
    held = TASK.heldout_indices()[:6]
    texts = {}
    records = []
    for k, i in enumerate(held):
        s = TASK[i]
        right = k % 2 == 0
        texts[i] = f"Answer: {s['answer'] if right else s['answer'] * 3 + 7}"
        records.append(dict(index=i, correct_strict=right, text=texts[i],
                            samples_strict=[1, 0, 0, 0, 0, 0, 0, 0]))
    items, by_type = wrong_answers(records, TASK, "run")
    assert len(items) == 3 and sum(t["wrong"] for t in by_type.values()) == 3
    assert sum(t["n"] for t in by_type.values()) == 6
    item = items[0]
    assert item["samples_right"] == 1 and item["samples"] == 8
    assert item["label"] == TASK[item["index"]]["answer"]
    assert item["text"] == texts[item["index"]] and item["cause"]
    table = format_table(by_type)
    assert "formula" in table.splitlines()[0] and len(table.splitlines()) == 1 + len(by_type)


def test_grpo_errors_on_a_finished_run(cfg, tmp_path, capsys):
    from grpo.cli import main
    from grpo.evaluation.errors import analyse
    from grpo.experiment import run_dir_for, run_pipeline
    cfg = cfg.with_overrides({"evaluation.n": 8})
    run_pipeline(cfg)
    run_dir = run_dir_for(cfg)
    result = analyse([run_dir], log=lambda *a: None)
    after = json.loads((run_dir / "eval_after.json").read_text())
    wrong = sum(not r["correct_strict"] for r in after["records"])
    assert sum(t["wrong"] for t in result["runs"][run_dir.name].values()) == wrong
    assert result["baseline"] is not None                    # found in _baselines/
    assert len(result["items"]) == wrong + sum(t["wrong"] for t in
                                               result["baseline"]["by_type"].values())
    out = tmp_path / "errors.json"
    assert main(["errors", str(run_dir), "--out", str(out)]) in (0, None)
    assert json.loads(out.read_text())["pooled"] == json.loads(json.dumps(result["pooled"]))
    assert "the base model" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no evaluated run"):
        main(["errors", str(tmp_path)])


def test_a_right_number_without_the_answer_line_is_wrong():
    """Strict accuracy is the metric, so an answer only the lenient parser credits is a
    wrong answer, caused by its missing Answer line."""
    i = TASK.heldout_indices()[0]
    s = TASK[i]
    rec = dict(index=i, correct=True, correct_strict=False, text=f"So it is {s['answer']}.")
    items, by_type = wrong_answers([rec], TASK, "run")
    assert [it["cause"] for it in items] == ["no answer"]
    assert by_type[s["qtype"]]["wrong"] == 1
