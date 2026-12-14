"""Which way of storing the model's weights to use on this GPU.

    grpo precision CONFIG [--precisions float32 4bit bfloat16 float16] [--out FILE]

Phase 0 found the 4-bit model no faster than unquantised weights on a T4, with
parts of it in bfloat16, which a T4 does not support natively. This study loads
the model once per precision and measures, on identical work:

- speed: seconds to sample one group of ``group_size`` answers forced to the
  full ``max_new_tokens`` (so every precision generates the same number of
  tokens; real answers stop earlier), and seconds to score and update on fixed
  reference answers (reference and policy log-probs, backward, optimizer step);
  plus seconds per greedy evaluation question on real questions;
- memory: GPU memory after loading and at the peak of the timed work;
- soundness: any NaN/inf in log-probs, loss or gradients (float16 can overflow
  above 65,504); how far each token's log-probability moves from float32's on
  the same answers (mean and max |delta log p|; exp of it is the factor the
  GRPO ratio would see); how many greedy answers are word for word float32's;
  strict accuracy and format on those questions.

``recommended`` is the fastest precision with no non-finite value whose mean
|delta log p| is at most ``MAX_DRIFT`` (per-token probabilities within about 5%
of float32's on average). The table is there to overrule it.

Resumable: the report is saved after each precision (``partial_path``), and a
rerun skips the precisions already measured.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Union

import numpy as np
import torch

from .algorithm import (
    build_prompt_ids,
    completion_mask,
    decoding_kwargs,
    generate_group,
    per_token_logps,
    true_lengths,
)
from .config import fingerprint_of
from .diagnostics import DIAGNOSE_KEYS, _sync, _Timer, environment
from .experiment import _free_gpu, _model_info, _peak_memory_gb, _reset_peak_memory, model_commit
from .model import load_policy
from .utils import load_json, save_json_atomic, set_seed

PRECISIONS = ("float32", "4bit", "bfloat16", "float16")
CHOICES = ("float32", "float16", "bfloat16", "4bit", "4bit:float16", "4bit:float32")
MAX_DRIFT = 0.05


def precision_config(cfg, name: str):
    """``cfg`` with the model stored as ``name`` ("4bit[:dtype]" or a dtype)."""
    if name not in CHOICES:
        raise ValueError(f"unknown precision {name!r}; choose from {CHOICES}")
    if name.startswith("4bit"):
        dtype = name.split(":")[1] if ":" in name else "auto"
        return cfg.with_overrides({"model.load_in_4bit": True, "model.dtype": dtype})
    return cfg.with_overrides({"model.load_in_4bit": False, "model.dtype": name})


def _reference(policy, task, cfg, questions: int) -> Dict[str, object]:
    """Answers sampled once (by the first precision) and their log-probs: every
    precision is then scored on exactly these tokens."""
    stop_ids, groups = policy.stop_token_ids(), []
    for idx in range(min(questions, task.train_pool)):
        pids = build_prompt_ids(policy, task.messages(task[idx]))
        seqs, plen = generate_group(policy, pids, cfg.algorithm.group_size, cfg.sampling)
        lengths = true_lengths(seqs, plen, stop_ids)
        mask = completion_mask(seqs.shape[0], seqs.shape[1], plen, lengths, policy.device)
        with torch.no_grad():
            logp = per_token_logps(policy, seqs, use_adapter=True)
        groups.append(dict(seqs=seqs.tolist(), plen=plen, lengths=list(lengths),
                           logp=logp[mask > 0].tolist()))
    return dict(groups=groups)


def _drift(policy, reference: dict) -> Dict[str, object]:
    diffs, nonfinite = [], 0
    for g in reference["groups"]:
        seqs = torch.tensor(g["seqs"], device=policy.device)
        mask = completion_mask(seqs.shape[0], seqs.shape[1], g["plen"], g["lengths"],
                               policy.device)
        with torch.no_grad():
            logp = per_token_logps(policy, seqs, use_adapter=True)[mask > 0].double().cpu()
        nonfinite += int((~torch.isfinite(logp)).sum())
        d = (logp - torch.tensor(g["logp"], dtype=torch.float64)).abs()
        diffs.append(d[torch.isfinite(d)])
    d = torch.cat(diffs) if diffs else torch.zeros(0)
    return dict(logprob_nonfinite=nonfinite,
                logprob_drift_mean=float(d.mean()) if d.numel() else None,
                logprob_drift_max=float(d.max()) if d.numel() else None,
                answer_tokens=int(d.numel()))


def _update_speed(policy, cfg, reference: dict) -> Dict[str, object]:
    """Seconds to score one fixed group with the reference and the policy and
    update on it (what a GRPO step does after sampling), and whether any loss or
    gradient was non-finite. The adapter is reset afterwards."""
    policy.reset()
    opt = torch.optim.AdamW(policy.trainable_parameters(), lr=cfg.training.lr)
    nonfinite, seconds = 0, []
    for i, g in enumerate(reference["groups"]):
        seqs = torch.tensor(g["seqs"], device=policy.device)
        mask = completion_mask(seqs.shape[0], seqs.shape[1], g["plen"], g["lengths"],
                               policy.device)
        with _Timer() as t:
            per_token_logps(policy, seqs, use_adapter=False)
            policy.model.train()
            logp = per_token_logps(policy, seqs, use_adapter=True, requires_grad=True)
            loss = -(logp * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(),
                                                  cfg.training.grad_clip)
            ok = bool(torch.isfinite(loss)) and bool(torch.isfinite(norm))
            if ok:
                opt.step()
        nonfinite += not ok
        if i:                                      # the first group warms the kernels up
            seconds.append(t.seconds)
    policy.reset()
    return dict(sec_per_update=float(np.mean(seconds)) if seconds else None,
                update_nonfinite=nonfinite)


def _generation_speed(policy, task, cfg) -> Dict[str, object]:
    """Seconds to sample one group forced to exactly ``max_new_tokens`` tokens."""
    pids = build_prompt_ids(policy, task.messages(task[0]))
    kw = decoding_kwargs(cfg.sampling, sample=True)
    kw["min_new_tokens"] = kw["max_new_tokens"]
    times = []
    for _ in range(3):                             # the first call warms up
        with _Timer() as t, torch.no_grad():
            policy.model.generate(pids, num_return_sequences=cfg.algorithm.group_size,
                                  pad_token_id=policy.tokenizer.pad_token_id, **kw)
        times.append(t.seconds)
    return dict(sec_per_full_group=float(np.mean(times[1:])), tokens_per_group=kw["max_new_tokens"])


def _greedy(policy, task, cfg, n: int) -> Dict[str, object]:
    from .evaluation import evaluate
    ev = evaluate(policy, task, cfg, n=n, k=0, show=0, log=lambda *a: None)
    return dict(texts=[r["text"] for r in ev["records"]], acc_strict=ev.get("acc_strict"),
                format=ev["format"], mean_len=ev["mean_len"],
                sec_per_question=ev["eval_sec"] / max(n, 1))


def _healthy(row: dict) -> bool:
    return ("skipped" not in row and row["logprob_nonfinite"] == 0
            and row["update_nonfinite"] == 0)


def recommend(report: dict) -> Dict[str, object]:
    rows = report["precisions"]
    ok = {n: r for n, r in rows.items() if _healthy(r)
          and (r["logprob_drift_mean"] or 0.0) <= MAX_DRIFT}
    if not ok:
        return dict(precision=None, reason="no precision was free of non-finite values and "
                                           f"within {MAX_DRIFT} mean |delta log p| of float32")
    speed = {n: (r["sec_per_full_group"] or 0) + (r["sec_per_update"] or 0) for n, r in ok.items()}
    best = min(speed, key=speed.get)
    return dict(precision=best, seconds_per_full_step=speed[best],
                reason=f"fastest of {sorted(ok)}: no non-finite values and mean |delta log p| "
                       f"<= {MAX_DRIFT}")


def precision_study(cfg, *, precisions: Sequence[str] = PRECISIONS, questions: int = 3,
                    eval_questions: int = 20, log: Callable = print,
                    partial_path: Optional[Union[str, Path]] = None) -> Dict[str, object]:
    from .data import build_task
    order = list(dict.fromkeys(precisions))
    for name in order:
        precision_config(cfg, name)                # validates the name
    task = build_task(cfg.task)
    fp = fingerprint_of(cfg, DIAGNOSE_KEYS, extra=dict(precisions=order, questions=questions,
                                                       eval_questions=eval_questions))
    report: Dict[str, object] = {}
    if partial_path and Path(partial_path).exists():
        try:
            saved = load_json(partial_path)
        except (OSError, ValueError):
            saved = {}
        if saved.get("_fingerprint") == fp:
            report = saved["report"]
            log(f"[precision] resuming: {', '.join(report['precisions'])} already measured")
    if not report:
        report = dict(config=cfg.experiment.name, environment=environment(), order=order,
                      reference_precision=None, reference=None, reference_texts=None,
                      precisions={})

    def save() -> None:
        if partial_path:
            save_json_atomic(dict(_fingerprint=fp, report=report), partial_path)

    for name in order:
        if name in report["precisions"]:
            continue
        if name.startswith("4bit") and (cfg.model.loader != "hf_lora"
                                        or not torch.cuda.is_available()):
            report["precisions"][name] = dict(skipped="4-bit weights need a GPU")
            save()
            continue
        c = precision_config(cfg, name)
        log(f"[precision] {name}: loading")
        set_seed(cfg.experiment.seed)
        _reset_peak_memory()
        policy = load_policy(c.model)
        _sync()
        info = _model_info(policy)
        row: Dict[str, object] = dict(
            weights=info["weights"], lm_head_dtype=info.get("lm_head_dtype"),
            commit=info.get("commit") or model_commit(c.model.name, c.model.revision),
            memory_after_load_gb=_peak_memory_gb())
        if report["reference"] is None:
            log(f"[precision] {name}: sampling the reference answers")
            report["reference"] = _reference(policy, task, c, questions)
            report["reference_precision"] = name
        log(f"[precision] {name}: log-prob drift, update and generation speed")
        _reset_peak_memory()
        row.update(_drift(policy, report["reference"]))
        row.update(_update_speed(policy, c, report["reference"]))
        row.update(_generation_speed(policy, task, c))
        row["peak_memory_gb"] = _peak_memory_gb()
        log(f"[precision] {name}: greedy answers to {eval_questions} test questions")
        greedy = _greedy(policy, task, c, eval_questions) if eval_questions else {}
        texts = greedy.pop("texts", None)
        if texts is not None:
            if report["reference_texts"] is None:
                report["reference_texts"] = texts
            ref = report["reference_texts"]
            greedy["same_greedy_answers"] = float(np.mean([a == b for a, b in
                                                           zip(texts, ref, strict=True)]))
        row.update(greedy)
        report["precisions"][name] = row
        save()
        del policy
        _free_gpu()
    report["recommended"] = recommend(report)
    report.pop("reference", None)                  # token ids: only needed while measuring
    if partial_path:
        Path(partial_path).unlink(missing_ok=True)
    return report


def _fmt(x, spec: str, none: str = "n/a") -> str:
    """``format(x, spec)``, or ``none`` right-aligned to the same width."""
    if x is None:
        width = "".join(ch for ch in spec.split(".")[0] if ch.isdigit())
        return none.rjust(int(width or 0))
    return format(x, spec)


def format_precision_report(r: Dict[str, object]) -> str:
    env = r["environment"]
    head = (f"{'precision':<14}{'s/group':>9}{'s/update':>10}{'s/question':>11}"
            f"{'load GB':>9}{'peak GB':>9}{'|dlogp| mean':>14}{'max':>8}{'same ans':>10}"
            f"{'strict':>8}{'format':>8}{'NaN/inf':>9}")
    lines = [f"Precision study on {env.get('device')} (reference: {r['reference_precision']})",
             head, "-" * len(head)]
    for name in r["order"]:
        row = r["precisions"].get(name, {})
        if "skipped" in row:
            lines.append(f"{name:<14}skipped: {row['skipped']}")
            continue
        bad = row["logprob_nonfinite"] + row["update_nonfinite"]
        lines.append(
            f"{name:<14}{_fmt(row['sec_per_full_group'], '>9.1f')}"
            f"{_fmt(row['sec_per_update'], '>10.2f')}"
            f"{_fmt(row.get('sec_per_question'), '>11.1f')}"
            f"{_fmt(row['memory_after_load_gb'], '>9.2f')}{_fmt(row['peak_memory_gb'], '>9.2f')}"
            f"{_fmt(row['logprob_drift_mean'], '>14.4f')}{_fmt(row['logprob_drift_max'], '>8.2f')}"
            f"{_fmt(row.get('same_greedy_answers'), '>10.0%')}"
            f"{_fmt(row.get('acc_strict'), '>8.0%')}{_fmt(row.get('format'), '>8.0%')}{bad:>9}")
    rec = r["recommended"]
    lines += ["", "s/group: sampling one group at full length; s/update: scoring and updating "
                  "on it; s/question: one greedy evaluation answer. |dlogp|: per answer token, "
                  "how far the log-probability moved from the reference precision's.",
              f"Recommended: {rec['precision']} ({rec['reason']})"]
    commits = {row.get("commit") for row in r["precisions"].values() if row.get("commit")}
    if commits:
        lines.append(f"Model commit: {', '.join(sorted(commits))}")
    return "\n".join(lines)
