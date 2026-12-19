"""Why answers are wrong: every wrong greedy answer of a run, sorted by cause.

Accuracy says how often the model is wrong; the fix depends on *why*. Each
question of the financial task is one known formula on the numbers it shows, so a
wrong answer can be tested against the mistakes that formula invites:

``no answer``           the strict parser reads no ``Answer: <number>``
``arithmetic slip``     the reasoning writes a calculation (``=`` or ``≈``) whose
                        result is off by more than the answer tolerance, 0.5%
                        ("0.4 / 1.6 = 0.30"): a wrong step the text itself shows
``formula: <name>``     the answer is what a named wrong formula gives on the
                        question's numbers ("divides by the new revenue", "the
                        increase only", ...), or the worked example's 25
``sign``, ``scale``     the right number with the wrong sign, or times 10, 100, 1000
``near miss``           within 2% of the label (an early rounding, say), no slip found
``other``               none of these

The checks run in that order and the first that applies is the cause. A slip comes
before a formula because it is what the text shows: an answer that only happens to
equal a wrong formula's value (-1 for a growth from $8.2B to $7.2B, reached by
"7.2 - 8.2 = -0.08") is a slip. Formula matches allow 1% (twice the answer
tolerance), so a wrong formula computed with a rounded intermediate still counts.

Each wrong answer also gets its **setup**: the first calculation it writes, from the
question's numbers (``(0.58 / 1.5) * 100``), evaluated exactly. ``calculator_right``
says whether that exact value is right by the task's own rule: what a calculator
would have answered with the model's own setup.

``grpo errors RUN_DIR ...`` classifies the greedy answers of each run's
``eval_after.json`` and, when it is found, of the base model's evaluation in
``_baselines/``, and writes every wrong answer with its question, label, cause and
how many of its 8 samples were right.
"""
from __future__ import annotations

import ast
import operator
import re
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

MATCH = 0.01          # a wrong formula's value counts within 1% (twice the 0.5% tolerance)
NEAR = 0.02           # a "near miss" is within 2% of the label
SLIP = 0.005          # a written calculation is wrong when its result is off by more than the
                      # answer tolerance (0.5%): enough to make the answer wrong
EXAMPLE_ANSWER = 25.0  # the one-shot example's answer ("Answer: 25")

# ------------------------------------------------------------------ the question's numbers
_PATTERNS = {
    "growth": re.compile(r"revenue of \$(?P<new>[\d.]+)B, compared to \$(?P<old>[\d.]+)B"),
    "margin": re.compile(r"revenue of \$(?P<rev>[\d.]+)B and operating profit of "
                         r"\$(?P<profit>[\d.]+)B"),
    "comparison": re.compile(r"Q1=\$(?P<q1>[\d.]+)B, Q2=\$(?P<q2>[\d.]+)B, "
                             r"Q3=\$(?P<q3>[\d.]+)B"),
    "projection": re.compile(r"revenue is \$(?P<cur>[\d.]+)B with a (?P<pct>\d+)% annual"),
}


def question_numbers(sample: dict) -> Dict[str, float]:
    """The numbers the question shows, by name (empty if its text is not recognised)."""
    m = _PATTERNS.get(sample.get("qtype", ""), re.compile(r"$^")).search(sample.get("context", ""))
    return {k: float(v) for k, v in m.groupdict().items()} if m else {}


def _div(a, b):
    return a / b if b else float("nan")


# The mistakes each formula invites: name -> value on the question's numbers.
WRONG_FORMULAS: Dict[str, Dict[str, Callable[..., float]]] = {
    "growth": {
        "divides by the new revenue": lambda new, old: _div(new - old, new) * 100,
        "new / old, not the change": lambda new, old: _div(new, old) * 100,
        "a fraction, not percent": lambda new, old: _div(new - old, old),
        "the change in $B": lambda new, old: new - old,
        "old / new": lambda new, old: _div(old, new) * 100,
    },
    "margin": {
        "a fraction, not percent": lambda rev, profit: _div(profit, rev),
        "revenue / profit": lambda rev, profit: _div(rev, profit),
        "revenue / profit, in percent": lambda rev, profit: _div(rev, profit) * 100,
        "the cost share": lambda rev, profit: _div(rev - profit, rev) * 100,
        "the profit in $B": lambda rev, profit: profit,
    },
    "comparison": {
        "Q1 + Q2 only": lambda q1, q2, q3: q1 + q2,
        "Q2 + Q3 only": lambda q1, q2, q3: q2 + q3,
        "Q1 + Q3 only": lambda q1, q2, q3: q1 + q3,
        "the average": lambda q1, q2, q3: (q1 + q2 + q3) / 3,
        "one quarter": lambda q1, q2, q3: q3,
    },
    "projection": {
        "the increase only": lambda cur, pct: cur * pct / 100,
        "a decline instead of growth": lambda cur, pct: cur * (1 - pct / 100),
        "adds the percent as $B": lambda cur, pct: cur + pct,
        "the growth rate as a whole number": lambda cur, pct: cur * (1 + pct),
        "two years of growth": lambda cur, pct: cur * (1 + pct / 100) ** 2,
        "the current revenue": lambda cur, pct: cur,
    },
}


def _close(a: float, b: float, rel: float) -> bool:
    return abs(a - b) <= rel * max(abs(b), 1e-9)


# ------------------------------------------------------------------ written calculations
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv}
_NORMALISE = [(re.compile(r"(?<=\d),(?=\d{3}\b)"), ""),              # 1,234 -> 1234
              (re.compile(r"\$|\bbillion\b|(?<=\d)\s*B\b"), ""),     # $1.2B -> 1.2
              (re.compile(r"[×✕∗·]|(?<=[\d)])\s*[xX]\s*(?=[\d(])"), "*"),
              (re.compile(r"÷"), "/"), (re.compile(r"[−–]"), "-"),
              (re.compile(r"≈|≅|~="), "=")]                         # "is about" is "is"
_EXPR = r"[\d.\s()+\-*/%]*\d[\d.\s()+\-*/%]*"
_TAIL = re.compile(rf"({_EXPR})$")
_HEAD = re.compile(rf"^({_EXPR})")
_FULL = re.compile(rf"^\s*({_EXPR})\s*$")


def _evaluate(expr: str) -> Optional[Tuple[float, bool]]:
    """(value, has_operator) of a plain arithmetic expression, or None. A number with %
    is that number over 100 (and the % is not an operator)."""
    raw = expr.strip()
    has_operator = bool(re.search(r"[\d)%]\s*[-+*/]\s*[(\d.]", raw))
    expr = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", raw)
    if not expr or "%" in expr:
        return None
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        raise ValueError
    try:
        return ev(tree), has_operator
    except (ValueError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def _normalise(line: str) -> str:
    for a, b in _NORMALISE:
        line = a.sub(b, line)
    return line


def setup(text: str) -> Optional[Tuple[str, float]]:
    """The first calculation the text writes, as (expression, exact value): the first
    part between ``=`` signs that is wholly an arithmetic expression with an operator
    ("(0.58 / 1.5) * 100", "4.8 * (1 + 0.06)", "4.3 + 1.9 + 1.9"). None if there is none."""
    for line in text.splitlines():
        for part in _normalise(line).split("="):
            m = _FULL.match(part)
            if not m:
                continue
            value = _evaluate(m.group(1))
            if value is not None and value[1]:
                return m.group(1).strip(), value[0]
    return None


def calculator_right(sample: dict, text: str) -> Optional[bool]:
    """Whether the text's setup, evaluated exactly, is right by the task's own rule (a
    percentage may be written as a fraction: "(3.3 - 2.6) / 2.6"). None without a setup."""
    from ..data.financial import verify_answer
    found = setup(text)
    if found is None:
        return None
    value = found[1]
    factors = (1, 100) if sample.get("answer_type") == "percentage" else (1,)
    return any(verify_answer(value * f, sample["answer"], sample.get("answer_type", "dollar"))
               == 1.0 for f in factors)


def arithmetic_slips(text: str) -> List[str]:
    """Calculations written as ``expression = result`` whose result is off by more than
    ``SLIP``. A result that differs by exactly a factor of 100 is a percent conversion
    ("0.25 = 25"), not a slip."""
    slips = []
    for line in text.splitlines():
        parts = _normalise(line).split("=")
        for left, right in zip(parts, parts[1:], strict=False):
            lm, rm = _TAIL.search(left), _HEAD.search(right.strip())
            if not lm or not rm:
                continue
            left_expr, right_expr = lm.group(1).lstrip(". "), rm.group(1).rstrip(". ")
            lhs, rhs = _evaluate(left_expr), _evaluate(right_expr)
            if lhs is None or rhs is None or not lhs[1]:
                continue                  # only an expression with an operator is checked
            got, want = rhs[0], lhs[0]
            if any(_close(got, want * f, SLIP) for f in (1, 100, 0.01)):
                continue
            slips.append(f"{left_expr.strip()} = {right_expr.strip()} (is {want:.6g})")
    return slips


# ------------------------------------------------------------------ one answer
def classify(sample: dict, text: str, pred: Optional[float]) -> Tuple[str, str]:
    """(cause, detail) of a wrong answer ``pred`` (the strict parse of ``text``)."""
    label = float(sample["answer"])
    if pred is None:
        return "no answer", "no Answer: <number> the strict parser can read"
    slips = arithmetic_slips(text)
    if slips:
        return "arithmetic slip", slips[0]
    nums = question_numbers(sample)
    if nums:
        for name, f in WRONG_FORMULAS.get(sample["qtype"], {}).items():
            value = f(**nums)
            if value == value and not _close(value, label, MATCH) and _close(pred, value, MATCH):
                return f"formula: {name}", f"{name} gives {value:.4g}"
    if not _close(EXAMPLE_ANSWER, label, MATCH) and _close(pred, EXAMPLE_ANSWER, 1e-9):
        return "formula: the worked example's answer", "25, the one-shot example's answer"
    if label and _close(pred, -label, MATCH):
        return "sign", f"{pred:g} for {label:g}"
    for f in (10, 100, 1000, 0.1, 0.01, 0.001):
        if label and _close(pred, label * f, MATCH):
            return "scale", f"{pred:g} is {f:g} x {label:g}"
    if _close(pred, label, NEAR):
        return "near miss", f"{pred:g} for {label:g} ({(pred - label) / label:+.1%})"
    return "other", f"{pred:g} for {label:g}"


def cause_group(cause: str) -> str:
    """The cause without the formula's name ("formula: the increase only" -> "formula")."""
    return cause.split(":")[0]


# ------------------------------------------------------------------ a whole evaluation
def wrong_answers(records: List[dict], task, run: str) -> Tuple[List[dict], Dict[str, dict]]:
    """Every wrong greedy answer of an evaluation, classified, and per question type the
    number of questions, of wrong answers and of each cause."""
    items, by_type = [], {}
    for r in records:
        sample = task[r["index"]]
        qtype = sample.get("qtype", "?")
        t = by_type.setdefault(qtype, dict(n=0, wrong=0, calculator_right=0, causes=Counter()))
        t["n"] += 1
        if r["correct_strict"]:
            continue
        pred = task.parse(r.get("text", ""), strict=True)
        cause, detail = classify(sample, r.get("text", ""), pred)
        found, fixed = setup(r.get("text", "")), calculator_right(sample, r.get("text", ""))
        t["wrong"] += 1
        t["causes"][cause] += 1
        t["calculator_right"] += bool(fixed)
        samples = r.get("samples_strict")
        items.append(dict(run=run, index=r["index"], qtype=qtype, context=sample.get("context"),
                          question=sample.get("question"), label=sample["answer"],
                          pred=pred, cause=cause, detail=detail, text=r.get("text", ""),
                          setup=found[0] if found else None,
                          setup_value=found[1] if found else None, calculator_right=fixed,
                          samples_right=sum(samples) if samples else None,
                          samples=len(samples) if samples else None))
    return items, {k: dict(v, causes=dict(v["causes"].most_common()))
                   for k, v in sorted(by_type.items())}


def _pooled(per_run: Dict[str, dict]) -> dict:
    out = {}
    for by_type in per_run.values():
        for qtype, t in by_type.items():
            o = out.setdefault(qtype, dict(n=0, wrong=0, calculator_right=0, causes=Counter()))
            o["n"] += t["n"]
            o["wrong"] += t["wrong"]
            o["calculator_right"] += t.get("calculator_right", 0)
            o["causes"].update(t["causes"])
    return {k: dict(v, causes=dict(v["causes"].most_common())) for k, v in sorted(out.items())}


def analyse(run_dirs, baseline: bool = True, log=print) -> dict:
    """``grpo errors``: the wrong greedy answers of each run (and of the base model,
    from the evaluation the runs were compared against), classified and pooled."""
    from ..config import from_dict
    from ..data import build_task
    from ..experiment import eval_fingerprint
    from ..utils import load_json

    result = dict(runs={}, baseline=None, items=[])
    tasks = {}
    base_path = None
    for d in map(Path, run_dirs):
        if not (d / "eval_after.json").exists() or not (d / "train.json").exists():
            raise ValueError(f"no evaluated run in {d} (eval_after.json and train.json)")
        cfg = from_dict(load_json(d / "train.json")["config"])
        if cfg.task.name != "financial":
            raise ValueError(f"the causes are those of the financial task, not {cfg.task.name!r}")
        key = repr(cfg.task)
        task = tasks.setdefault(key, build_task(cfg.task))
        items, by_type = wrong_answers(load_json(d / "eval_after.json")["records"], task, d.name)
        result["runs"][d.name] = by_type
        result["items"] += items
        log(f"{d.name}: {sum(t['wrong'] for t in by_type.values())} wrong of "
            f"{sum(t['n'] for t in by_type.values())}")
        candidate = d.parent / "_baselines" / f"{eval_fingerprint(cfg)}.json"
        if baseline and base_path is None and candidate.exists():
            base_path, base_task = candidate, task
    if len(tasks) > 1:
        raise ValueError("the runs were evaluated on different tasks; analyse them separately")
    result["pooled"] = _pooled(result["runs"])
    if base_path is not None:
        items, by_type = wrong_answers(load_json(base_path)["records"], base_task, "base model")
        result["baseline"] = dict(path=str(base_path), by_type=by_type)
        result["items"] += items
        log(f"base model: {sum(t['wrong'] for t in by_type.values())} wrong of "
            f"{sum(t['n'] for t in by_type.values())} ({base_path.name})")
    return result


def format_table(by_type: Dict[str, dict]) -> str:
    """Wrong answers by question type and cause group, as a text table; the last column
    counts those whose own setup, evaluated exactly, would have been right."""
    groups = ["no answer", "arithmetic slip", "formula", "sign", "scale", "near miss", "other"]
    rows = [f"{'type':<11} {'wrong':>9}  " + "  ".join(f"{g:>9}" for g in groups)
            + "  calculator right"]
    for qtype, t in by_type.items():
        counts = Counter()
        for cause, c in t["causes"].items():
            counts[cause_group(cause)] += c
        rows.append(f"{qtype:<11} {t['wrong']:>4}/{t['n']:<4}  "
                    + "  ".join(f"{counts[g]:>9}" for g in groups)
                    + f"  {t.get('calculator_right', 0):>16}")
    return "\n".join(rows)
