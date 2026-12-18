import numpy as np
import pytest

from grpo.algorithm import group_advantages
from grpo.config import RewardComponentConfig, RewardConfig
from grpo.data import FinancialTask, extract_answer, verify_answer
from grpo.rewards import (
    REWARD_COMPONENTS,
    CompositeReward,
    RewardComponent,
    build_reward,
    graded_score,
    partial_mass,
    validate_reward,
)

TASK = FinancialTask(size=10, train_pool=8)
TRUTH = {"answer": 39.0, "answer_type": "percentage"}
GROUP = ["Margin = 4.6/11.8 = 0.39\nAnswer: 39", "Answer: 38.98", "Answer: 37.33",
         "Answer: 256.5", "roughly 30 percent", "I cannot determine this."]


def reward(*comps):
    return build_reward(RewardConfig(tuple(RewardComponentConfig(*c) for c in comps)), TASK)


GRADED = (("correct_graded", 1.0, {"lam": 0.3, "kappa": 0.2}), ("format", 0.1, {}))
BINARY = (("correct_binary", 1.0, {}), ("format", 0.1, {}))
GATED = (("correct_gated", 1.0, {"lam": 0.3, "kappa": 0.2}), ("format", 0.1, {}))


@pytest.mark.parametrize("text,expected", [
    ("Answer: 23%", 23.0), ("Answer: 8.4 B", 8.4), ("Answer: 5\nAnswer: 7.5", 7.5),
    ("Answer: $2.24", 2.24), ("Final Answer: 37%", 37.0), ("Answer: -12.5", -12.5),
    ("no numbers here", None),
    ("Answer: $1,234.50", 1234.5), ("Answer: 12,345,678", 12345678.0),
    ("Answer: \u22125.2", -5.2), ("Answer: -$5.2", -5.2), ("Answer: $-5.2", -5.2),
    ("Answer: \uff0d3", -3.0),
    ("Answer: 12,34", 12.0),                  # not groups of three: the number ends at the comma
    ("Answer: 5, then 6", 5.0),
    ("the total is 1,234.5", 1234.5),         # fallback
    ("down \u22124.5%", -4.5),                # fallback keeps the Unicode minus
])
def test_extract_answer(text, expected):
    assert extract_answer(text) == expected


def test_legacy_parser_is_run6s():
    """Run 6's parser read the thousands separator as the end of the number and
    lost a Unicode minus: the strict pattern failed and the fallback read +5.2."""
    assert extract_answer("Answer: $1,234.50", legacy=True) == 1.0
    assert extract_answer("Answer: \u22125.2", legacy=True) == 5.2
    assert extract_answer("Answer: \u22125.2", allow_fallback=False, legacy=True) is None
    assert extract_answer("Answer: -$5.2", legacy=True) == 5.2


def test_parser_changes_nothing_else():
    """Differential check on random texts without commas, Unicode minus or a
    minus before "$" or "-": the new parser reads exactly what Run 6's did."""
    import random
    import re
    rng = random.Random(0)
    pieces = ["Answer:", "Answer: ", "Final Answer:", "$", "-", ".", " ", "\n", "x", "%",
              "0", "1", "7", "12", "3.5", "8.25.0.0", "B"]
    checked = 0
    for _ in range(5000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 12)))
        if re.search(r"-[$-]", text):
            continue
        checked += 1
        for fb in (True, False):
            assert extract_answer(text, fb) == extract_answer(text, fb, legacy=True), text
    assert checked > 3000


def test_malformed_number_does_not_crash():
    assert extract_answer("Answer: 8.25.0.0") is not None


def test_fallback_can_be_disabled():
    assert extract_answer("Final answer: 8.7") == 8.7
    assert extract_answer("Final answer: 8.7", allow_fallback=False) is None


def test_validation_suite_passes_and_rejects_unsafe_lambda():
    validate_reward(0.3, 0.2)
    with pytest.raises(AssertionError, match="SAFETY"):
        validate_reward(0.6, 0.2)


def test_graded_values():
    g = lambda p: graded_score(p, TRUTH, TASK.verify, 0.3, 0.2)
    assert g(39.0) == 1.0
    assert g(38.9) == 1.0                                         # within 0.5% of 39
    assert abs(g(38.7) - 0.2887) < 1e-3                           # 0.77% off: partial credit
    assert abs(g(37.33) - 0.2422) < 1e-3
    assert g(256.5) < 1e-6
    assert g(float("nan")) == 0.0 and g(None) == 0.0


def test_near_miss_is_distinguished_only_by_graded():
    b, _ = reward(*BINARY).score_group(GROUP, TRUTH)
    g, _ = reward(*GRADED).score_group(GROUP, TRUTH)
    assert b[2] == b[3] == 0.1                                    # binary: near miss == blunder
    assert g[2] > g[3]                                            # graded ranks them
    assert len({round(x, 6) for x in b}) == 3 and len({round(x, 6) for x in g}) == 5


def test_gated_component_closes_the_format_loophole():
    """Run 6's failure: 'Final answer: 8.7' earned full correctness credit through
    the parser fallback while skipping the format reward."""
    s = {"answer": 8.7, "answer_type": "dollar"}
    graded, gated = reward(*GRADED), reward(*GATED)
    loophole, contract = "Total = 8.7\nFinal answer: 8.7", "Total = 8.7\nAnswer: 8.7"
    assert graded.score(loophole, s)[0] == pytest.approx(1.0)
    assert gated.score(loophole, s)[0] == 0.0
    assert graded.score(contract, s)[0] == pytest.approx(1.1)
    assert gated.score(contract, s)[0] == pytest.approx(1.1)


@pytest.mark.parametrize("text", [
    "Growth is 6%, so 4.8 * 1.06 = 5.088\nAnswer: 5.088",   # right, in the contract
    "Answer: 5.0",                                           # close: partial credit
    "Answer: 9.1",                                           # far off
    "...so revenue is 5.088 million.",                       # right, no tag
    "Final answer: 5.088",                                   # right, wrong tag
    "Answer: five point one",                                # tag, no number
])
def test_gated_equals_graded_inside_the_contract_and_pays_nothing_outside(text):
    """The reward contract: wherever the strict parser reads an answer, the gated
    reward is exactly the graded one; elsewhere correctness earns nothing."""
    s = {"answer": 5.088, "answer_type": "dollar"}
    task = FinancialTask(size=10, train_pool=8)
    graded, gated = reward(*GRADED), reward(*GATED)
    g, parts_g = graded.score(text, s)
    t, parts_t = gated.score(text, s)
    if task.parse(text, strict=True) is not None:
        assert t == g and parts_t["correct_gated"] == parts_g["correct_graded"]
    else:
        assert parts_t["correct_gated"] == 0.0 and t == g - parts_g["correct_graded"]


def test_the_worked_example_of_the_reward_loophole():
    s = {"answer": 5.088, "answer_type": "dollar"}
    graded, gated = reward(*GRADED), reward(*GATED)
    untagged, tagged, close = "...so revenue is 5.088 million.", "Answer: 5.088", "Answer: 5.0"
    assert graded.score(untagged, s)[0] == pytest.approx(1.0)      # nearly the full reward...
    assert graded.score(tagged, s)[0] == pytest.approx(1.1)        # ...of the right answer
    assert gated.score(untagged, s)[0] == 0.0
    assert gated.score(tagged, s)[0] == pytest.approx(1.1)
    partial = 0.3 * np.exp(-abs(5.0 - 5.088) / 5.088 / 0.2) + 0.1
    assert partial == pytest.approx(0.375, abs=1e-3)
    assert graded.score(close, s)[0] == pytest.approx(partial, abs=1e-3)
    assert gated.score(close, s)[0] == pytest.approx(partial, abs=1e-3)


def test_gated_rejects_every_contract_violation():
    s = {"answer": 8.7, "answer_type": "dollar"}
    gated = reward(*GATED)
    for text in ["8.7", "Final answer: 8.7", "Answer: eight point seven", "answer: 8.7"]:
        assert gated.score(text, s)[1]["correct_gated"] == 0.0, text
    assert gated.score("Answer: 8.7", s)[1]["correct_gated"] == 1.0


def test_format_bonus_needs_a_number_the_strict_parser_reads():
    """Run 6 paid the 0.1 format bonus for the tag alone; the gated correctness
    component then read no answer from the same text."""
    s = {"answer": 7.0, "answer_type": "dollar"}
    legacy = FinancialTask(size=10, train_pool=8, strict_format=False)
    tag_only = "The Answer: is 7 then 8"
    for comps in (GRADED, BINARY, GATED):
        assert reward(*comps).score(tag_only, s)[1]["format"] == 0.0
        assert reward(*comps).score("Answer: 7", s)[1]["format"] == 1.0
    old = build_reward(RewardConfig(tuple(RewardComponentConfig(*c) for c in GATED)), legacy)
    assert old.score(tag_only, s)[1] == {"correct_gated": 0.0, "format": 1.0}


def test_binary_reproduces_the_original_reward():
    reg = reward(*BINARY)
    for text, gt, at in [("Answer: 39", 39.0, "percentage"), ("Answer: 37.33", 39.0, "percentage"),
                         ("about 30 percent", 39.0, "percentage"), ("Answer: 8.4 B", 8.4, "dollar"),
                         ("cannot determine", 5.1, "dollar")]:
        original = verify_answer(extract_answer(text), gt, at) + 0.1 * ("Answer:" in text)
        assert reg.score(text, {"answer": gt, "answer_type": at})[0] == pytest.approx(original)


def test_fault_isolation():
    reg = CompositeReward([RewardComponent("boom", lambda t, s: 1 / 0, 1.0),
                           RewardComponent("nan", lambda t, s: float("nan"), 1.0),
                           RewardComponent("format", lambda t, s: 1.0, 0.1)])
    total, _ = reg.score("Answer: 5", TRUTH)
    assert total == pytest.approx(0.1)
    assert reg.failures == {"boom": 1, "nan": 1, "format": 0}


def test_unknown_component_and_bad_params_rejected():
    with pytest.raises(KeyError, match="reward component"):
        reward(("nope", 1.0, {}))
    with pytest.raises(ValueError, match="bad params"):
        reward(("format", 0.1, {"lam": 0.3}))


def test_lambda_violation_warns_at_build_time():
    with pytest.warns(UserWarning, match="2\\*lam < 1"):
        reward(("correct_graded", 1.0, {"lam": 0.6, "kappa": 0.2}))


def test_custom_component_plugs_in_by_name():
    @REWARD_COMPONENTS.register("test_brevity")
    def brevity(task, max_chars=10):
        return lambda t, s: float(len(t) <= max_chars)
    r = reward(("test_brevity", 0.5, {"max_chars": 5}), ("format", 0.1, {}))
    assert r.score("Answer: 1", TRUTH)[1] == {"test_brevity": 0.0, "format": 1.0}
    assert r.score("abc", TRUTH)[0] == pytest.approx(0.5)


def test_affine_invariance_and_saturated_component_is_inert():
    r = np.array([1.1, 0.1, 1.1, 0.1, 0.1, 0.0])
    base = group_advantages(r.tolist())
    for transformed in (r * 100, r + 7):
        assert np.allclose(group_advantages(transformed.tolist()).numpy(), base.numpy(), atol=1e-3)
    corr = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert np.allclose(group_advantages(corr).numpy(),
                       group_advantages([c + 0.1 for c in corr]).numpy(), atol=1e-6)


def test_partial_mass_ignores_correct_answers_and_uses_fixed_lambda():
    texts = ["Answer: 39", "Answer: 37.33", "Answer: 256.5"]
    pm = partial_mass(TASK, texts, TRUTH, 0.3, 0.2)
    assert pm == pytest.approx((0.24222 + 0.0) / 2, abs=1e-3)
    assert partial_mass(TASK, texts, TRUTH, 0.6, 0.2) == pytest.approx(2 * pm)
