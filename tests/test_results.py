"""The figures in README.md and docs/RESULTS.md, recomputed from docs/data/.

Each test rebuilds the text of a table row or a sentence from the experiment's
saved summary and requires the document to contain it, so a figure cannot drift
from its data."""
import json
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from grpo.evaluation.errors import calculator_right, cause_group, classify
from grpo.stats import mcnemar_exact, mean_sd, t_quantile, welch_test

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
RESULTS = (ROOT / "docs" / "RESULTS.md").read_text()
README = (ROOT / "README.md").read_text()


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def column(runs, key):
    return [runs[seed][key] for seed in ("1", "2", "3")]


def half_up(x):
    """One decimal, halves rounded up (44.25 -> 44.3), as the documents do."""
    return str(Decimal(str(round(100 * x, 6))).quantize(Decimal("0.1"), ROUND_HALF_UP))


def seeds(values):
    return " / ".join(map(half_up, values)) + "%"


def spread(values):
    s = mean_sd(values)
    return f"{100 * s['mean']:.1f} ± {100 * s['sd']:.1f}"


def signed(x, digits=1):
    return f"{100 * x:+.{digits}f}".replace("-", "−")


def comparison(reference, candidate, digits=1):
    w = welch_test(reference, candidate)
    return (f"{signed(w['diff'])} pp (95% CI {signed(w['ci_low'], digits)} to "
            f"{signed(w['ci_high'], digits)})", w["p_value"])


def requires(text, *fragments):
    missing = [f for f in fragments if f not in text]
    assert not missing, missing


ONE = load("batched_seeds")["one_per_update"]                  # one question per update
PUBLISHED = load("objective_matched")["runs"]["base"]          # published.yaml
UNBIASED = load("objective_matched")["runs"]["unbiased"]
CURRENT = load("objective_matched")["runs"]["matched"]         # base.yaml
GATED = load("reward")["runs"]["gated"]


def test_every_data_file_is_documented():
    listed = (DATA / "README.md").read_text()
    for path in DATA.glob("*.json"):
        requires(listed, f"`{path.name}`")
        requires(RESULTS, f"`{path.name}`")


def test_current_method():
    for metric in ("sampled", "greedy"):
        after = column(CURRENT, f"{metric}_after")
        before = CURRENT["1"][f"{metric}_before"]
        s = mean_sd(after)
        half = t_quantile(0.975, 2) * s["sd"] / 3 ** 0.5
        change = s["mean"] - before
        requires(RESULTS, f"| {100 * before:.1f}% | {seeds(after)} |", spread(after),
                 f"{signed(change)} pp",
                 f"(95% CI {signed(change - half)} to {signed(change + half)})")
        requires(README, f"{100 * before:.1f}%", f"{spread(after)}%", f"{signed(change)} pp")
    assert column(CURRENT, "format_after") == [1, 1, 1]
    before = load("batched_eval")["reference"]["format"]
    requires(RESULTS, f"| {100 * before:.1f}% | 100 / 100 / 100% | 100% | {signed(1 - before)} pp")
    requires(README, f"| {100 * before:.1f}% | 100% | {signed(1 - before)} pp |")
    # the reward experiment's reference runs are the same three runs
    for seed, run in load("reward")["runs"]["base"].items():
        assert run["sampled_after"] == CURRENT[seed]["sampled_after"]


def test_run6_reproduction():
    rows = {r["key"]: r for r in load("phase0")["run6"]["comparison"]["rows"]}
    for r in rows.values():
        if "better" in r:
            assert r["p_value"] == pytest.approx(mcnemar_exact(r["worse"], r["better"]))
    names = {"Strict accuracy (primary)": "**Strict accuracy**", "Lenient accuracy": "Lenient",
             "1step accuracy": "1-step", "2step accuracy": "2-step",
             "Format compliance": "Format compliance", "pass@1 (sampled)": "pass@1"}
    table = RESULTS[RESULTS.index("### 1. Run 6"):RESULTS.index("### 2.")]
    for r in rows.values():
        if r["label"] not in names:
            continue
        line = next(x for x in table.splitlines() if x.startswith("|") and names[r["label"]] in x)
        requires(line, f"{100 * r['before']:.1f}%", f"{100 * r['after']:.1f}%")
        if r["delta_pp"]:
            requires(line, f"{r['delta_pp']:+.1f} pp".replace("-", "−"))
        if "better" in r:
            requires(line, f"{r['better']} / {r['worse']}")
            shown = float(line.rstrip("| ").split("|")[-1])
            assert shown == pytest.approx(r["p_value"], rel=0.1)


def test_precision_table():
    p = load("precision")["precision"]["precisions"]
    for key, name in (("float32", "**float32**"), ("float16", "float16"),
                      ("bfloat16", "bfloat16"), ("4bit", "4-bit")):
        line = next(x for x in RESULTS.splitlines() if x.startswith(f"| {name} | "))
        requires(line, f"{p[key]['sec_per_full_group']:.1f}", f"{p[key]['sec_per_update']:.1f}",
                 f"{p[key]['peak_memory_gb']:.1f}", f"{100 * p[key]['acc_strict']:.0f}%",
                 f"{20 * p[key]['same_greedy_answers']:.0f}/20",
                 f"{p[key]['logprob_drift_mean']:.2g}")


def test_noise_floor_and_sampled_score():
    for name, label in (("noise_floor", "float32"), ("noise_floor_4bit", "4-bit")):
        d = load(name)
        runs = d["noise_floor"]["runs"] if "noise_floor" in d else d["runs"]
        before, after = runs[0]["acc_before"], [r["acc_after"] for r in runs]
        requires(RESULTS, f"| {label} | {100 * before:.1f}% | {seeds(after)} | "
                          f"+{spread([a - before for a in after])} pp")
    sampled = load("sampled_eval")["seeds"]
    before = load("sampled_eval")["base"]
    for metric, bold in (("greedy_strict", ""), ("sampled_strict", "**")):
        change = [sampled[s][metric] - before[metric] for s in ("1", "2", "3")]
        s = mean_sd(change)
        requires(RESULTS, f"| {100 * before[metric]:.1f}% | {seeds(column(sampled, metric))} | "
                          f"{bold}+{spread(change)} pp{bold} | "
                          f"{bold}{s['mean'] / s['sd']:.1f}{bold} |")


def test_batched_evaluation():
    d = load("batched_eval")
    assert all(b["same_text"] == b["n"] == 200 for b in d["batches"])
    minutes = [d["reference"]["minutes"], *(b["minutes"] for b in d["batches"])]
    requires(RESULTS, "| minutes | " + " | ".join(f"{m:.2f}" for m in minutes[:-1])
             + f" | **{minutes[-1]:.2f}** |",
             f"from {d['noise_floor_reference']['eval_minutes_then']} to "
             f"{d['full']['minutes']:.1f} minutes")


def test_learning_curve():
    d = load("learning_curve")
    curve = {p["step"]: 100 * p["sampled_strict"] for p in d["curve"]}
    cells = [f"**{v:.1f}**" if step == 60 else f"{v:.1f}" for step, v in curve.items()]
    requires(RESULTS, "| " + " | ".join(cells) + " |",
             f"rose {curve[60] - curve[0]:.1f} points",
             f"{100 * d['run']['sampled_after']:.1f}% against {100 * ONE['1']['sampled']:.1f}%")


def test_eight_questions_per_update():
    one, eight = column(ONE, "sampled"), column(PUBLISHED, "sampled_after")
    text, p = comparison(one, eight)
    requires(RESULTS, f"{seeds(one)} ({spread(one)})", f"{seeds(eight)} (**{spread(eight)}**)",
             f"**Adopted:** {text}, p = {p:.3f}")
    requires(README, f"({signed(welch_test(one, eight)['diff'])} pp, p = {p:.3f})")
    one, eight = column(ONE, "greedy"), column(PUBLISHED, "greedy_after")
    text, p = comparison(one, eight)
    requires(RESULTS, f"{seeds(one)} ({spread(one)})", f"{seeds(eight)} ({spread(eight)})",
             f"Greedy: {text}, p = {p:.2f}")


def test_corrected_objective():
    published = column(PUBLISHED, "sampled_after")
    for runs, bold in ((PUBLISHED, ""), (UNBIASED, ""), (CURRENT, "**")):
        sampled = column(runs, "sampled_after")
        requires(RESULTS, f"{seeds(sampled)} ({bold}{spread(sampled)}{bold}) | "
                          f"{spread(column(runs, 'greedy_after'))}% | "
                          f"{mean_sd(column(runs, 'kl_last'))['mean']:.3f} |")
    text, p = comparison(published, column(UNBIASED, "sampled_after"))
    requires(RESULTS, f"{text}, p = {p:.3f}")
    text, p = comparison(published, column(CURRENT, "sampled_after"), digits=2)
    requires(RESULTS, f"{text}, p = {p:.2f}")
    beta = load("objective_matched")["beta"]
    assert round(0.04 * (beta["pooled"]["spread"] + 1e-4), 4) == beta["beta"] == 0.0123
    requires(RESULTS, f"mean reward spread of {beta['pooled']['spread']:.3f}")


def test_gated_reward():
    graded, gated = column(CURRENT, "sampled_after"), column(GATED, "sampled_after")
    text, p = comparison(graded, gated)
    requires(RESULTS, f"**Inconclusive, not adopted:** {text}, p = {p:.2f}")
    for runs in (load("reward")["runs"]["base"], GATED):
        sampled = column(runs, "sampled_after")
        loophole = mean_sd(column(runs, "loophole_sampled_after"))["mean"]
        requires(RESULTS, f"{seeds(sampled)} ({spread(sampled)}) | "
                          f"{spread(column(runs, 'greedy_after'))}% | "
                          f"{100 * loophole:.1f}% of samples |")
    rounding = load("reward")["rounding"]["base_model"]["all"]
    assert (rounding["wrong"], rounding["one_decimal"], rounding["whole"]) == (81, 0, 4)


def test_update_speed_and_export():
    d = load("polish")
    assert d["rho"]["updates"] == 360 and d["rho"]["max_ratio_dev"] == 0
    s = d["verdicts"]["seconds_per_update"]
    old = (s["reference"], s["reference_again"])
    requires(RESULTS, f"{s['current']:.1f} s each, against {old[0]:.1f} and {old[1]:.1f} s")
    assert 0.145 < 1 - s["current"] / (sum(old) / 2) < 0.16              # "about 15% less"
    alone = d["export"]["transformers_only"]
    assert (alone["questions"], alone["adapter_same"], alone["merged_same"]) == (8, 8, 8)
    assert d["export"]["adapter_check"]["max_abs_logit_diff"] == 0
    merged = d["export"]["merged_check"]["max_abs_logit_diff"]
    requires(RESULTS, f"at most {merged:.1e}".replace("e-0", "e-"))


def test_wrong_answers():
    """The causes are recomputed from the saved texts: the file's own ``cause`` field
    comes from the first classifier."""
    kind = {"growth": "percentage", "margin": "percentage"}
    causes, wrong, by_type = {"trained": Counter(), "base": Counter()}, {}, Counter()
    for x in load("errors")["items"]:
        sample = dict(qtype=x["qtype"], context=x["context"], question=x["question"],
                      answer=x["label"], answer_type=kind.get(x["qtype"], "dollar"))
        who = "base" if x["run"] == "base model" else "trained"
        causes[who][cause_group(classify(sample, x["text"], x["pred"])[0])] += 1
        assert calculator_right(sample, x["text"])          # the setup is right every time
        wrong.setdefault(x["run"], set()).add(x["index"])
        by_type[x["qtype"]] += who == "trained"
    assert causes == {"trained": {"arithmetic slip": 222, "near miss": 2},
                      "base": {"arithmetic slip": 81, "no answer": 6}}
    requires(RESULTS, "| 222 | 81 |", "| 2 | 0 |", "| 0 | 6 |", "**224 of 224** | **87 of 87**",
             "| 376 of 600 (62.7%) | 113 of 200 (56.5%) |",
             f"sums {by_type['comparison']} of 156, growth {by_type['growth']} of 147, "
             f"margin {by_type['margin']} of 141, projection {by_type['projection']} of 156")
    requires(README, "All 224 wrong greedy answers")
    base = wrong.pop("base model")
    fixed = [len(base - w) for _, w in sorted(wrong.items())]
    broke = [len(w - base) for _, w in sorted(wrong.items())]
    requires(RESULTS, f"fixed {min(fixed)}–{max(fixed)} of", f"broke {min(broke)}–{max(broke)} of")
    p = [mcnemar_exact(b, f) for b, f in zip(broke, fixed, strict=True)]
    shown = re.search(r"McNemar p = ([\d.]+), ([\d.]+), ([\d.]+)\)", RESULTS).groups()
    assert [float(x) for x in shown] == [round(p[0], 2), round(p[1], 3), round(p[2], 2)]
