"""TECH_DEBT A4: how often a wrong answer is the label rounded too coarsely."""
import pytest

from grpo.data import FinancialTask
from grpo.evaluation import coarse_rounding, rounded_to


@pytest.mark.parametrize("pred, truth, decimals, expected", [
    (2.5, 2.53, 1, True),        # $2.53B answered as $2.5B
    (2.6, 2.55, 1, True),        # a tie, rounded up
    (2.5, 2.55, 1, True),        # a tie, rounded down
    (2.4, 2.53, 1, False),       # one decimal, but not the nearest
    (2.53, 2.53, 1, False),      # two decimals
    (5.0, 5.088, 0, True),
    (5.0, 5.088, 1, False),      # 5.1 is the one-decimal rounding
    (6.0, 5.088, 0, False),
    (-1.2, -1.24, 1, True),
])
def test_rounded_to(pred, truth, decimals, expected):
    assert rounded_to(pred, truth, decimals) is expected


def test_coarse_rounding_counts_only_rejected_answers_that_are_rounded_labels():
    task = FinancialTask(size=400, train_pool=200)
    proj = [i for i in task.heldout_indices() if task[i]["qtype"] == "projection"]
    # one projection whose one-decimal rounding the 0.5% tolerance rejects, one it accepts
    rejected = next(i for i in proj if not task.verify(round(task[i]["answer"], 1), task[i]))
    accepted = next(i for i in proj if task.verify(round(task[i]["answer"], 1), task[i])
                    and round(task[i]["answer"], 1) != task[i]["answer"])
    whole = next(i for i in proj if not task.verify(round(task[i]["answer"]), task[i])
                 and abs(round(task[i]["answer"]) - task[i]["answer"]) > 0.05)
    t = lambda i, x: dict(index=i, text=f"Revenue grows.\nAnswer: {x}")
    records = [t(rejected, round(task[rejected]["answer"], 1)),     # rounded and wrong
               t(accepted, round(task[accepted]["answer"], 1)),     # rounded but within 0.5%
               t(whole, round(task[whole]["answer"])),              # a whole number, wrong
               t(proj[0], task[proj[0]]["answer"] * 2),             # simply wrong
               dict(index=proj[1], text="no answer here")]          # unreadable
    out = coarse_rounding(task, records)
    p = out["projection"]
    assert (p["questions"], p["parsed"], p["wrong"]) == (5, 4, 3)
    assert (p["one_decimal"], p["whole"]) == (1, 1)
    assert p["share"] == pytest.approx(2 / 5)
    assert out["all"]["questions"] == 5
