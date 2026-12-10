"""Synthetic financial reasoning with numerically verifiable answers.

Four templates (growth, margin, sum of quarters, one-year projection), one or
two arithmetic steps each. Because every answer is a number, the reward is a
program rather than a learned model: the RLVR setting.

Dataset versions
----------------
``version: 1`` is the generator that produced the reported run (Run 6),
kept byte-for-byte so that run stays reproducible. It has a labelling bug:
the growth label is computed from the exact growth rate, but the question
shows the new revenue rounded to one decimal, so the label is often not what
the shown numbers give (63 of 104 growth questions in the training pool, 11
of the first 60 held-out questions). Example: "$1.2B compared to $1.0B" is
20%, labelled 17%.

``version: 2`` draws exactly the same questions (identical random draws and
text) and computes every label from the numbers the question shows, rounded
to two decimals. Use it for all new experiments.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

import numpy as np

from .base import TASKS, Sample, Task
from .financial_probes import PROBES

# ------------------------------------------------------------------ tolerance
# "relative" (default since 2.1): correct when |pred - answer| <= max(REL_TOLERANCE * |answer|,
# floor). 0.5% absorbs rounding (every label is the shown numbers' result to two decimals, so
# an exact or two-decimal answer is always accepted) but not arithmetic: probe A4's 5.184 for
# 5.088 is 1.9% off. The floor only matters near zero, e.g. a 0.4% growth rate.
# "absolute" is the Run 6 rule: +/-0.5 points, +/-$0.10, ... whatever the answer's size, which
# credited 99% of projections computed with a growth rate one point off (tools/tolerance_study.py).
TOLERANCE_MODES = ("relative", "absolute")
REL_TOLERANCE = 0.005
TOLERANCE_FLOOR: Dict[str, float] = {"percentage": 0.05, "dollar": 0.005, "ratio": 0.005,
                                     "integer": 0.0}
TOLERANCE: Dict[str, float] = {"percentage": 0.5, "dollar": 0.1, "ratio": 0.01, "integer": 0.0}
_FLOAT_SLACK = 1e-9     # so an answer exactly on the bound is not rejected by float rounding

# ------------------------------------------------------------------ output contract
ANSWER_TAG = "Answer:"
# A number: digits with an optional decimal part, or digits grouped in threes by commas
# ("1,234.50"). Never [\d.]+: it matches "8.25.0.0", and float() then raises inside a
# rollout loop.
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
# The sign may come before or after the dollar sign: "-$5.2" and "$-5.2".
ANSWER_RE = re.compile(rf"Answer:\s*(-?)\$?(-?)({_NUM})")
NUMBER_RE = re.compile(rf"-?(?:{_NUM})")
# Unicode minus signs a model may write instead of "-": the minus sign, small and
# full-width hyphen-minus. Without this "Answer: \u22125.2" has no strict answer and the
# fallback reads +5.2.
_MINUS = str.maketrans({"\u2212": "-", "\ufe63": "-", "\uff0d": "-"})
# Run 6's patterns (task.legacy_parser): "1,234.50" reads as 1, a Unicode minus is lost.
LEGACY_ANSWER_RE = re.compile(r"Answer:\s*\$?(-?\d+(?:\.\d+)?)")
LEGACY_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _number(text: str) -> float:
    return float(text.replace(",", ""))


def extract_answer(text: str, allow_fallback: bool = True,
                   legacy: bool = False) -> Optional[float]:
    """The last ``Answer: <number>`` wins. With ``allow_fallback`` the last number
    anywhere in the text is used when there is no tag. Never raises.

    Reads thousands separators ("1,234.50" -> 1234.5), a Unicode minus
    ("\u22125.2" -> -5.2) and a sign before the dollar sign ("-$5.2").
    ``legacy=True`` is Run 6's parser, which read those as 1, +5.2 (fallback)
    and +5.2 (fallback).

    Measured: the fallback decouples correctness from format. In Run 6 the
    model learned to write "Final answer: 8.7", which the fallback parses, so
    format compliance fell 61.7% -> 20.0%. ``correct_gated`` uses
    ``allow_fallback=False``.
    """
    if legacy:
        m = LEGACY_ANSWER_RE.findall(text)
        if m:
            return float(m[-1])
        nums = LEGACY_NUMBER_RE.findall(text) if allow_fallback else []
        return float(nums[-1]) if nums else None
    text = text.translate(_MINUS)
    m = ANSWER_RE.findall(text)
    if m:
        before, after, digits = m[-1]
        value = _number(digits)
        return -value if "-" in (before, after) else value
    if not allow_fallback:
        return None
    nums = NUMBER_RE.findall(text)
    return _number(nums[-1]) if nums else None


def has_answer_tag(text: str) -> bool:
    """Run 6's format check: the tag anywhere, with or without a number after it."""
    return ANSWER_TAG in text


def follows_contract(text: str, legacy_parser: bool = False) -> bool:
    """The output contract: an ``Answer: <number>`` the strict parser can read.

    The format reward and the format metric use this, so they agree with
    ``correct_gated`` and strict accuracy. Run 6's tag-only check
    (``has_answer_tag``) paid the format bonus for "The Answer: is 7 then 8",
    from which the strict parser reads no answer at all."""
    return extract_answer(text, allow_fallback=False, legacy=legacy_parser) is not None


def verify_answer(predicted, ground_truth, answer_type, tolerance: Optional[Dict] = None,
                  mode: str = "relative", rel: float = REL_TOLERANCE) -> float:
    """1.0 if ``predicted`` matches ``ground_truth``, else 0.0.

    ``mode="relative"``: within ``max(rel * |truth|, floor)``, the floor per answer
    type from ``tolerance`` (default ``TOLERANCE_FLOOR``). ``mode="absolute"``:
    within the type's fixed tolerance from ``tolerance`` (default ``TOLERANCE``),
    the Run 6 rule. Integers match after rounding in both modes.

    None-safe and NaN-safe; never raises (an exception inside a rollout loop
    looks like a hang, not an error).
    """
    if mode not in TOLERANCE_MODES:
        raise ValueError(f"tolerance mode must be one of {TOLERANCE_MODES}, got {mode!r}")
    if predicted is None or ground_truth is None:
        return 0.0
    try:
        p, g = float(predicted), float(ground_truth)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(p) and math.isfinite(g)):
        return 0.0
    if answer_type == "integer":
        return 1.0 if round(p) == round(g) else 0.0
    if mode == "absolute":
        tol = (tolerance or TOLERANCE).get(answer_type, TOLERANCE.get(answer_type, 0.01))
        return 1.0 if abs(p - g) <= tol else 0.0
    floor = (tolerance or TOLERANCE_FLOOR).get(answer_type,
                                               TOLERANCE_FLOOR.get(answer_type, 0.005))
    return 1.0 if abs(p - g) <= max(rel * abs(g), floor) + _FLOAT_SLACK else 0.0


# ------------------------------------------------------------------ generator
def _make(rng: np.random.RandomState, version: int) -> Sample:
    """One question. Both versions make the same random draws in the same
    order, so they produce identical questions; only the labels differ."""
    qt = str(rng.choice(["growth", "margin", "comparison", "projection"]))
    if qt == "growth":                                                  # 2-step
        ro = round(rng.uniform(0.5, 10), 1)
        g = round(rng.uniform(-0.2, 0.5), 2)
        rn = round(ro * (1 + g), 1)
        answer = round(g * 100, 1) if version == 1 else round((rn - ro) / ro * 100, 2)
        return dict(context=f"In Q3 2024, the company reported revenue of ${rn}B, "
                            f"compared to ${ro}B in Q3 2023.",
                    question="What was the year-over-year revenue growth rate in percent?",
                    answer=answer, answer_type="percentage", steps=2, qtype=qt)
    if qt == "margin":                                                  # 1-step
        rev = round(rng.uniform(1, 15), 1)
        m = round(rng.uniform(0.05, 0.4), 2)
        profit = round(rev * m, 2)
        answer = round(m * 100, 1) if version == 1 else round(profit / rev * 100, 2)
        return dict(context=f"The company generated revenue of ${rev}B and operating "
                            f"profit of ${profit}B in the fiscal year.",
                    question="What was the operating margin in percent?",
                    answer=answer, answer_type="percentage", steps=1, qtype=qt)
    if qt == "comparison":                                              # 1-step
        q1, q2, q3 = (round(rng.uniform(1, 5), 1) for _ in range(3))
        answer = round(q1 + q2 + q3, 1 if version == 1 else 2)
        return dict(context=f"Quarterly revenues: Q1=${q1}B, Q2=${q2}B, Q3=${q3}B.",
                    question="What is the total revenue in $B for the first three quarters?",
                    answer=answer, answer_type="dollar", steps=1, qtype=qt)
    cur = round(rng.uniform(2, 10), 1)                                  # 2-step projection
    g = round(rng.uniform(0.05, 0.25), 2)
    pct = round(g * 100, 0)
    answer = round(cur * (1 + g), 1) if version == 1 else round(cur * (1 + pct / 100), 2)
    return dict(context=f"Current annual revenue is ${cur}B with a {pct:.0f}% annual growth rate.",
                question="What is the projected revenue in $B for next year?",
                answer=answer, answer_type="dollar", steps=2, qtype=qt)


def generate(n: int, seed: int, version: int) -> List[Sample]:
    if version not in (1, 2):
        raise ValueError(f"financial task version must be 1 or 2, got {version}")
    rng = np.random.RandomState(seed)
    return [_make(rng, version) for _ in range(n)]


# ------------------------------------------------------------------ prompt
# Measured: a 0.5B model ignores format INSTRUCTIONS but copies format
# DEMONSTRATIONS. Without the worked example the first run stalled (format 0%,
# 75-100% of steps degenerate). The prompt defines the contract the reward checks.
SYSTEM_PROMPT = ("You are a precise financial analyst. Reason step by step, then end "
                 "with your final answer on its own line as: Answer: <number>")
ONE_SHOT_USER = ("Revenue was $2.0B this year and $1.6B last year.\n\n"
                 "What was the revenue growth rate in percent?")
ONE_SHOT_ASSISTANT = "Growth = (2.0 - 1.6) / 1.6 = 0.4 / 1.6 = 0.25 = 25%\nAnswer: 25"


def build_messages(sample: Sample) -> List[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ONE_SHOT_USER},
        {"role": "assistant", "content": ONE_SHOT_ASSISTANT},
        {"role": "user", "content": f"{sample.get('context', '')}\n\n{sample['question']}"},
    ]


# ------------------------------------------------------------------ task
@TASKS.register("financial")
class FinancialTask(Task):
    name = "financial"

    def __init__(self, size: int = 500, seed: int = 42, train_pool: int = 400, version: int = 2,
                 tolerance: Optional[Dict[str, float]] = None, dedup_eval: bool = True,
                 tolerance_mode: str = "relative", rel_tolerance: float = REL_TOLERANCE,
                 strict_format: bool = True, legacy_parser: bool = False):
        if tolerance_mode not in TOLERANCE_MODES:
            raise ValueError(f"tolerance_mode must be one of {TOLERANCE_MODES}")
        self.version = version
        self.dedup_eval = dedup_eval
        self.tolerance_mode, self.rel_tolerance = tolerance_mode, rel_tolerance
        self.strict_format, self.legacy_parser = strict_format, legacy_parser
        base = TOLERANCE_FLOOR if tolerance_mode == "relative" else TOLERANCE
        self.tolerance = {**base, **(tolerance or {})}
        self.samples = generate(size, seed, version)
        if not 0 < train_pool < size:
            raise ValueError("train_pool must be inside (0, size)")
        self.train_pool = train_pool

    @classmethod
    def from_config(cls, cfg) -> "FinancialTask":
        return cls(size=cfg.size, seed=cfg.seed, train_pool=cfg.train_pool,
                   version=cfg.version, tolerance=cfg.tolerance, dedup_eval=cfg.dedup_eval,
                   tolerance_mode=cfg.tolerance_mode, rel_tolerance=cfg.rel_tolerance,
                   strict_format=cfg.strict_format, legacy_parser=cfg.legacy_parser)

    def messages(self, sample: Sample) -> List[dict]:
        return build_messages(sample)

    def parse(self, text: str, strict: bool = False) -> Optional[float]:
        return extract_answer(text, allow_fallback=not strict, legacy=self.legacy_parser)

    def verify(self, pred, sample: Sample) -> bool:
        return verify_answer(pred, sample.get("answer"), sample.get("answer_type"),
                             self.tolerance, self.tolerance_mode, self.rel_tolerance) == 1.0

    def follows_format(self, text: str) -> bool:
        if self.strict_format:
            return follows_contract(text, self.legacy_parser)
        return has_answer_tag(text)

    def subgroup(self, sample: Sample) -> str:
        return f"{sample['steps']}step"

    def probes(self) -> List[Sample]:
        return [dict(p) for p in PROBES]
