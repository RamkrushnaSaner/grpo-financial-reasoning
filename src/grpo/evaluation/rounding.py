"""How often a wrong answer is the right answer rounded too coarsely (TECH_DEBT A4).

The relative tolerance accepts answers within 0.5% of the label, so a projection
of $2.53B answered as $2.5B (1.2% off) counts as wrong. That is deliberate, but
if the model often rounds this way the fix is to ask for two decimals in the
question, not to loosen the tolerance. This report measures it from evaluation
records: for every greedy answer the strict parser reads and the task rejects,
whether it equals the label rounded to one decimal or to a whole number.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, Optional


def rounded_to(pred: float, truth: float, decimals: int) -> bool:
    """True if ``pred`` is ``truth`` rounded to ``decimals`` places, either way at a
    tie: it has at most that many decimals and is within half a unit of ``truth``."""
    unit = 10.0 ** -decimals
    scaled = pred / unit
    slack = 1e-9 * max(1.0, abs(scaled))
    return (abs(scaled - round(scaled)) <= slack
            and abs(pred - truth) <= unit / 2 + 1e-9 * max(1.0, abs(truth)))


def coarse_rounding(task, records: Iterable[dict]) -> Dict[str, dict]:
    """Per question type and in total: questions, greedy answers the strict parser
    reads, those the task rejects, and how many of those are the label rounded to
    one decimal (``one_decimal``) or to a whole number (``whole``, not counted in
    ``one_decimal``). ``share`` is ``one_decimal + whole`` over the questions."""
    out: Dict[str, dict] = defaultdict(lambda: dict(questions=0, parsed=0, wrong=0,
                                                    one_decimal=0, whole=0))
    for r in records:
        sample = task[int(r["index"])]
        truth = sample.get("answer")
        kind = sample.get("qtype", sample.get("subgroup", "all"))
        for key in (kind, "all"):
            out[key]["questions"] += 1
        pred: Optional[float] = task.parse(r.get("text") or "", strict=True)
        if pred is None or truth is None or not math.isfinite(pred):
            continue
        for key in (kind, "all"):
            out[key]["parsed"] += 1
        if task.verify(pred, sample):
            continue
        hit = ("one_decimal" if rounded_to(pred, truth, 1) and not rounded_to(truth, truth, 1)
               else "whole" if rounded_to(pred, truth, 0) and not rounded_to(truth, truth, 0)
               else None)
        for key in (kind, "all"):
            out[key]["wrong"] += 1
            if hit:
                out[key][hit] += 1
    for v in out.values():
        v["share"] = (v["one_decimal"] + v["whole"]) / v["questions"] if v["questions"] else 0.0
    return dict(out)
