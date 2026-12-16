"""Statistics used by telemetry, evaluation and reports. Pure NumPy, no model.

Before/after comparisons are PAIRED: both models answer the same questions,
so the right test looks at the questions whose outcome changed (McNemar),
not at two independent proportions.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def standard_error_pp(n: int) -> float:
    """Conservative (p = 0.5) standard error of ONE proportion, in percentage points.
    A rough precision guide for a single number; not a test of a difference."""
    return 100 * math.sqrt(0.25 / n)


def window_mean(series: Sequence[Optional[float]], first: bool = True, w: int = 15) -> float:
    """Mean of the first or last ``w`` values (None ignored). Window means, not
    single endpoints: each step averages only G samples."""
    s = [float(x) for x in series if x is not None]
    part = s[:w] if first else s[-w:]
    return float(np.mean(part)) if part else float("nan")


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. ``b`` = pairs that went right -> wrong,
    ``c`` = wrong -> right. Unchanged pairs carry no information."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_binary(before: Sequence[bool], after: Sequence[bool]) -> Dict[str, float]:
    """Paired comparison of a yes/no outcome on the same questions."""
    if len(before) != len(after):
        raise ValueError("paired outcomes must have equal length")
    b = sum(1 for x, y in zip(before, after, strict=True) if x and not y)
    c = sum(1 for x, y in zip(before, after, strict=True) if y and not x)
    n = len(before)
    return dict(n=n, before=sum(before) / n if n else float("nan"),
                after=sum(after) / n if n else float("nan"),
                worse=b, better=c, p_value=mcnemar_exact(b, c))


def paired_bootstrap_ci(before: Sequence[float], after: Sequence[float], n_boot: int = 10_000,
                        seed: int = 0, level: float = 0.95) -> Dict[str, float]:
    """Mean paired difference (after - before) with a percentile bootstrap CI.
    For continuous per-question metrics such as pass@1 and answer length."""
    d = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if d.size == 0:
        return dict(n=0, mean_diff=float("nan"), ci_low=float("nan"), ci_high=float("nan"))
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return dict(n=int(d.size), mean_diff=float(d.mean()), ci_low=float(lo), ci_high=float(hi))


def holm(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Holm-Bonferroni adjusted p-values, in the input order (None passes through).

    Comparing m runs with the base model is m tests: at alpha = 0.05 each, the
    chance that at least one looks significant by luck grows with m (about 23%
    for 5 runs). Holm controls that family-wise error and is never less powerful
    than plain Bonferroni: sort ascending, multiply the i-th smallest by (m - i),
    keep the sequence non-decreasing, cap at 1."""
    idx = [i for i, p in enumerate(p_values) if p is not None]
    m = len(idx)
    out: List[Optional[float]] = [None] * len(p_values)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: p_values[j])):
        running = max(running, min(1.0, (m - rank) * float(p_values[i])))
        out[i] = running
    return out


def mean_sd(values: Sequence[float]) -> Dict[str, float]:
    """Mean, sample standard deviation (ddof=1; nan for one value), min and max."""
    v = np.asarray([float(x) for x in values], dtype=float)
    if v.size == 0:
        return dict(n=0, mean=float("nan"), sd=float("nan"), min=float("nan"),
                    max=float("nan"))
    return dict(n=int(v.size), mean=float(v.mean()),
                sd=float(v.std(ddof=1)) if v.size > 1 else float("nan"),
                min=float(v.min()), max=float(v.max()))


def answer_agreement(reference: Sequence[dict], records: Sequence[dict]) -> Dict[str, object]:
    """How far two evaluations of the same questions agree, record by record: identical
    answer text, identical token count, identical strict verdict, and the questions
    whose text differs. Used to check that a faster way of evaluating (batching) gives
    the answers of the original one."""
    if [r["index"] for r in reference] != [r["index"] for r in records]:
        raise ValueError("the evaluations are of different questions")
    pairs = list(zip(reference, records, strict=True))
    differ = [a["index"] for a, b in pairs if a["text"] != b["text"]]
    return dict(n=len(records), same_text=len(records) - len(differ),
                same_tokens=sum(a["tokens"] == b["tokens"] for a, b in pairs),
                same_strict=sum(a["correct_strict"] == b["correct_strict"] for a, b in pairs),
                strict_reference=float(np.mean([r["correct_strict"] for r in reference])),
                strict=float(np.mean([r["correct_strict"] for r in records])),
                differing_questions=differ)


METRICS = ("greedy_strict", "sampled_strict")


def question_scores(records: Sequence[dict], metric: str,
                    k: Optional[int] = None) -> Dict[int, float]:
    """Each question's score, by question index.

    ``greedy_strict``: 1 if the greedy answer is correct and in the required format.
    ``sampled_strict``: the share of the question's first ``k`` sampled answers (all of
    them by default) that are; questions without samples are left out.
    """
    if metric == "greedy_strict":
        return {r["index"]: float(r["correct_strict"]) for r in records}
    if metric != "sampled_strict":
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    out = {}
    for r in records:
        if "samples_strict" in r:
            draws = r["samples_strict"] if k is None else r["samples_strict"][:k]
            if k is not None and len(draws) < k:
                raise ValueError(f"question {r['index']} has {len(draws)} samples, not {k}")
            out[r["index"]] = float(np.mean(draws))
    return out


def paired_change(before: Sequence[dict], after: Sequence[dict], metric: str,
                  k: Optional[int] = None) -> Dict[str, float]:
    """The change ``after - before`` on the questions both evaluations scored: its mean,
    its standard error (sd of the per-question changes / sqrt(n)), z = mean / se, and n.
    The standard error is the measurement noise of one comparison: how much the change
    would move if other questions had been drawn."""
    b, a = question_scores(before, metric, k), question_scores(after, metric, k)
    common = sorted(set(b) & set(a))
    if len(common) < 2:
        raise ValueError("fewer than 2 questions scored by both evaluations")
    d = np.array([a[i] - b[i] for i in common])
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    mean = float(d.mean())
    return dict(mean=mean, se=se, z=mean / se if se > 0 else float("nan"), n=len(d))


def stability(base: Sequence[dict], runs: Sequence[Sequence[dict]], metric: str,
              k: Optional[int] = None) -> Dict[str, object]:
    """How steadily a metric measures training, from several runs (seeds) of one config
    against their shared base-model evaluation.

    Per run: ``paired_change``. Across runs: the mean change, the sd of the changes
    (seed noise plus measurement noise), and ``signal_to_noise`` = mean / sd, the
    number that decides how many seeds a comparison needs (higher is better). Also the
    mean within-run z: how clearly one run's change stands out of its measurement noise.
    """
    per_run = [paired_change(base, r, metric, k) for r in runs]
    changes = [p["mean"] for p in per_run]
    sd = float(np.std(changes, ddof=1)) if len(changes) > 1 else float("nan")
    mean = float(np.mean(changes))
    return dict(metric=metric, k=k, runs=per_run, mean_change=mean, sd_change=sd,
                signal_to_noise=mean / sd if sd and sd > 0 else float("nan"),
                mean_z=float(np.mean([p["z"] for p in per_run])),
                mean_se=float(np.mean([p["se"] for p in per_run])))


def paired_mean_test(before: Sequence[float], after: Sequence[float]) -> Dict[str, float]:
    """Paired test of a per-question score such as the share of a question's samples
    that are correct: the mean change, its standard error (sd of the per-question
    changes / sqrt(n)), the two-sided p-value of the normal approximation, and the
    95% interval. With 200 questions the mean is close to normal (central limit)."""
    d = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if len(d) < 2:
        raise ValueError("a paired test needs at least 2 questions")
    mean, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    p = (1.0 if mean == 0 else 0.0) if se == 0 else math.erfc(abs(mean / se) / math.sqrt(2))
    return dict(mean=mean, se=se, p_value=p, ci_low=mean - 1.96 * se,
                ci_high=mean + 1.96 * se, n=len(d))
