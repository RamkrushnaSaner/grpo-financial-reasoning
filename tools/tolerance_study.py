"""What each answer-tolerance rule accepts, on base.yaml's 650 questions.

    python tools/tolerance_study.py

A tolerance should absorb rounding, not arithmetic. For every question this
computes the answer from the numbers the question shows, then checks:

- correct answers, exact or rounded to 2 or 1 decimals (should be ACCEPTED);
- plausible arithmetic slips (should be REJECTED): a growth rate divided by the
  new value, a margin 0.3 points off, a sum 0.1 off, a projection with the
  growth rate 1 or 2 points off (probe A4: 4.8 x 1.08 = 5.184 for 5.088), and
  any answer 1% or 2% off.

The relative rule (base.yaml) rejects one rounding that the absolute rule
(run6.yaml) accepts: projections rounded to one decimal ($2.5B for $2.53B),
which are 1-2% off. That is the price of rejecting the slips: at that precision
a correct answer and a rate one point off can be the same number, and accepting
coarser answers would let a policy raise its reward by giving vaguer ones.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from grpo.data import FinancialTask  # noqa: E402


def shown(s):
    c = s["context"]
    return ([float(x) for x in re.findall(r"\$(-?\d+(?:\.\d+)?)B", c)],
            [float(x) for x in re.findall(r"(\d+)% annual", c)])


def exact(s):
    d, pct = shown(s)
    q = s["qtype"]
    if q == "growth":
        return (d[0] - d[1]) / d[1] * 100
    if q == "margin":
        return d[1] / d[0] * 100
    if q == "comparison":
        return sum(d[:3])
    return d[0] * (1 + pct[0] / 100)


def slips(s):
    d, pct = shown(s)
    q, out = s["qtype"], {}
    if q == "growth":
        out["growth divided by the new value"] = (d[0] - d[1]) / d[0] * 100
    if q == "margin":
        out["margin 0.3 points off"] = d[1] / d[0] * 100 + 0.3
    if q == "comparison":
        out["sum 0.1 off"] = sum(d[:3]) + 0.1
    if q == "projection":
        out["projection, rate 1 point off"] = d[0] * (1 + (pct[0] + 1) / 100)
        out["projection, rate 2 points off (A4)"] = d[0] * (1 + (pct[0] + 2) / 100)
    out["any answer 1% off"] = exact(s) * 1.01
    out["any answer 2% off"] = exact(s) * 1.02
    return out


def main() -> None:
    rules = {"absolute (Run 6)": FinancialTask(size=650, tolerance_mode="absolute"),
             "relative 0.5% (base)": FinancialTask(size=650)}
    samples = next(iter(rules.values())).samples
    width = 40
    head = f"{'':<{width}}" + "".join(f"{k:>22}" for k in rules)
    print(head + "\n" + "-" * len(head))
    print("should be ACCEPTED (correct answers)")
    for name, f in {"exact": exact, "rounded to 2 decimals": lambda s: round(exact(s), 2),
                    "rounded to 1 decimal": lambda s: round(exact(s), 1)}.items():
        print(f"  {name:<{width - 2}}" + "".join(
            f"{np.mean([t.verify(f(s), s) for s in samples]):>22.1%}" for t in rules.values()))
    print("should be REJECTED (arithmetic slips)")
    for k in sorted({k for s in samples for k in slips(s)}):
        sub = [(slips(s)[k], s) for s in samples if k in slips(s)]
        label = f"{k} (n={len(sub)})"
        print(f"  {label:<{width - 2}}" + "".join(
            f"{np.mean([t.verify(p, s) for p, s in sub]):>22.1%}" for t in rules.values()))
    share = np.array([0.1 / abs(s["answer"]) if s["answer_type"] == "dollar" else
                      0.5 / abs(s["answer"]) for s in samples if s["answer"]])
    print(f"\nabsolute rule: tolerance as a share of the answer: median {np.median(share):.1%}, "
          f"above 2% for {np.mean(share > 0.02):.0%} of questions")


if __name__ == "__main__":
    main()
