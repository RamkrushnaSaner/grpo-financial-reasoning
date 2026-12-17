"""Phase 0: measure the real model on the real GPU before a long job.

    grpo diagnose CONFIG [--set k=v ...] [--out FILE]

Four measurements, each of which decides a setting or a number in the docs:

1. Environment and model: GPU, CUDA and library versions; the Hugging Face
   commit actually loaded (pin it as ``model.revision``); parameter dtypes; the
   model's own ``generation_config``, which ``generate`` falls back on for any
   setting a call leaves out.
2. Sampling gap: how far the config's training sampling is from the policy's own
   distribution, which the GRPO loss assumes. ``generate`` returns, for every
   answer token, the raw logits (the policy, pi) and the scores it actually
   sampled from after every filter (q). Reported per answer token: the total
   variation distance between pi and q, the share of pi's mass that q removes
   entirely, and KL(q || pi) estimated on the sampled tokens. All three are 0 for
   on-policy sampling; for ``run6.yaml`` they measure how off-policy Run 6 was.
3. Speed and memory: seconds per GRPO step (rollouts, scoring, update) and per
   greedy evaluation question, for groups of 6 and 12, with 4-bit and 16-bit
   weights on a GPU, plus a wall-clock estimate for the config's run.
4. Evaluation decoding: greedy strict and lenient accuracy, format compliance
   and answer length on the first held-out questions, with the config's
   evaluation decoding and with plain greedy (no repetition penalty).

Nothing is written to a run directory: the adapter is reset after every timed
update, and the result is one JSON file. While it runs, the report so far is
saved next to that file after each section, so an interrupted ``grpo diagnose``
resumes at the first unfinished section.
"""
from __future__ import annotations

import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from .algorithm import build_prompt_ids, decoding_kwargs, generate_group, grpo_step, true_lengths
from .config import fingerprint_of
from .experiment import (
    _free_gpu,
    _hardware,
    _model_info,
    _peak_memory_gb,
    _reset_peak_memory,
    frozen_dtype,
)
from .model import load_policy
from .rewards import build_reward
from .utils import load_json, save_json_atomic, set_seed

LIBRARIES = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "numpy")


def environment() -> Dict[str, object]:
    versions = {}
    for lib in LIBRARIES:
        try:
            versions[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            versions[lib] = None
    return dict(python=platform.python_version(), libraries=versions, **_hardware())


def model_facts(policy) -> Dict[str, object]:
    out = _model_info(policy)
    gc = getattr(policy.model, "generation_config", None)
    out["generation_config"] = None if gc is None else {
        k: v for k, v in gc.to_diff_dict().items() if not k.startswith("_")}
    return out


def _questions(task, n: int) -> List[int]:
    """The first ``n`` training questions (the gap and speed are measured on what
    training sees)."""
    return list(range(min(n, task.train_pool)))


def sampling_gap(policy, task, cfg, n_questions: int = 4) -> Dict[str, object]:
    """Distance between the distribution training samples from (q) and the
    policy's own (pi), over every answer token of ``n_questions`` groups."""
    algo, stop_ids = cfg.algorithm, policy.stop_token_ids()
    tv, cut, log_q_over_pi = [], [], []
    policy.model.eval()
    for idx in _questions(task, n_questions):
        pids = build_prompt_ids(policy, task.messages(task[idx]))
        plen = pids.shape[1]
        with torch.no_grad():
            out = policy.model.generate(
                pids, num_return_sequences=algo.group_size,
                pad_token_id=policy.tokenizer.pad_token_id, return_dict_in_generate=True,
                output_scores=True, output_logits=True,
                **decoding_kwargs(cfg.sampling, sample=True))
        lengths = true_lengths(out.sequences, plen, stop_ids)
        for t, (logits, scores) in enumerate(zip(out.logits, out.scores, strict=True)):
            live = [g for g in range(algo.group_size) if plen + t < lengths[g]]
            if not live:
                break
            logp = torch.log_softmax(logits[live].float(), -1)
            logq = torch.log_softmax(scores[live].float(), -1)
            p, q = logp.exp(), logq.exp()
            tv += (0.5 * (p - q).abs().sum(-1)).tolist()
            cut += p.masked_fill(q > 0, 0.0).sum(-1).tolist()
            y = out.sequences[live, plen + t].unsqueeze(1)
            log_q_over_pi += (logq.gather(1, y) - logp.gather(1, y)).squeeze(1).tolist()
    tv_a, cut_a = np.asarray(tv), np.asarray(cut)
    return dict(
        on_policy=cfg.sampling.on_policy, questions=n_questions, group_size=algo.group_size,
        answer_tokens=len(tv), generate_kwargs=decoding_kwargs(cfg.sampling, sample=True),
        tv_mean=float(tv_a.mean()) if tv else None,
        tv_p90=float(np.percentile(tv_a, 90)) if tv else None,
        mass_cut_mean=float(cut_a.mean()) if cut else None,
        tokens_with_over_10pct_cut=float((cut_a > 0.10).mean()) if cut else None,
        kl_q_pi=float(np.mean(log_q_over_pi)) if tv else None)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class _Timer:
    """Wall-clock of a block, with the GPU synchronised at both ends (kernels run
    asynchronously, so an unsynchronised timer measures the launch, not the work)."""
    def __enter__(self):
        _sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _sync()
        self.seconds = time.perf_counter() - self.t0
        return False


def step_speed(policy, task, cfg, group_sizes: Sequence[int] = (6, 12),
               n_questions: int = 2) -> List[Dict[str, object]]:
    """For each group size: seconds to sample one group (also the cost of pass@k
    with k = G per evaluation question) and seconds per full GRPO step (rollouts,
    both scoring passes, backward, optimizer). Skipped steps (no reward
    variation) do no update and are faster, so they are counted. The adapter is
    reset afterwards."""
    reward = build_reward(cfg.reward, task)
    prompts = [(build_prompt_ids(policy, task.messages(task[i])), task[i])
               for i in _questions(task, n_questions + 1)]
    rows = []
    for g in group_sizes:
        c = cfg.with_overrides({"algorithm.group_size": g})
        policy.reset()
        opt = torch.optim.AdamW(policy.trainable_parameters(), lr=cfg.training.lr)
        grpo_step(policy, *prompts[0], reward, opt, c)            # warm-up, not timed
        _reset_peak_memory()
        with _Timer() as rollout:
            for pids, _ in prompts[1:]:
                generate_group(policy, pids, g, c.sampling)
        with _Timer() as step:
            results = [grpo_step(policy, pids, s, reward, opt, c) for pids, s in prompts[1:]]
        n = len(prompts) - 1
        tokens = sum(sum(r.completion_lengths) for r in results)
        rows.append(dict(group_size=g, sec_per_rollout=rollout.seconds / n,
                         sec_per_step=step.seconds / n, tokens_per_sec=tokens / step.seconds,
                         mean_answer_tokens=tokens / (n * g),
                         skipped_steps=sum(r.skipped for r in results),
                         peak_memory_gb=_peak_memory_gb()))
    policy.reset()
    return rows


def evaluation_decoding_effect(policy, task, cfg, n: int = 30) -> Dict[str, object]:
    """Greedy evaluation of the base model on the first ``n`` held-out questions,
    with the config's decoding and with plain greedy. A difference here is a
    difference in the yardstick, not in the model."""
    from .evaluation import evaluate
    dec = cfg.evaluation.decoding
    plain = {"evaluation.decoding.inherit_model_defaults": False,
             "evaluation.decoding.repetition_penalty": 1.0}
    variants = {"config": cfg}
    if dec.inherit_model_defaults or dec.repetition_penalty != 1.0:
        variants["plain greedy"] = cfg.with_overrides(plain)
    gc = getattr(policy.model, "generation_config", None)
    inherited = getattr(gc, "repetition_penalty", None) if dec.inherit_model_defaults else None
    out = dict(questions=n, effective_repetition_penalty=inherited or dec.repetition_penalty)
    policy.reset()
    for name, c in variants.items():
        ev = evaluate(policy, task, c, n=n, k=0, show=0, log=lambda *a: None)
        out[name] = {k: ev.get(k) for k in ("acc_strict", "acc_overall", "format", "mean_len",
                                            "eval_sec")}
        out[name]["sec_per_question"] = ev["eval_sec"] / max(n, 1)
    return out


def estimate_minutes(cfg, speed: List[dict], eval_effect: Optional[dict]) -> Dict[str, object]:
    """Wall-clock estimate for ``grpo run`` of this config on this hardware, from
    steps timed one question per call. With ``training.questions_per_step`` B > 1 an
    update takes B questions, whose answers are sampled in one call, so the training
    part is an upper bound (on a T4, B = 8: 3.4 s per question against 7-8 s one at
    a time). Likewise the evaluation part: with ``evaluation.batch_size`` > 1 it is
    faster (on a T4, 64 per call: 19x for greedy answers)."""
    by_g = {r["group_size"]: r for r in speed}
    ev = cfg.evaluation
    out: Dict[str, object] = {}
    if cfg.algorithm.group_size in by_g:
        per_question = by_g[cfg.algorithm.group_size]["sec_per_step"]
        out["training"] = cfg.training.steps * cfg.training.questions_per_step * per_question / 60
    sampled = by_g.get(ev.k, {}).get("sec_per_rollout") if ev.k else 0.0
    if eval_effect and "training" in out and sampled is not None:
        k_n = min(ev.k_questions or ev.n, ev.n) if ev.k else 0
        greedy = eval_effect["config"]["sec_per_question"]
        out["one_evaluation"] = (ev.n * greedy + k_n * sampled) / 60
        out["run_with_cached_baseline"] = out["training"] + out["one_evaluation"]
        out["run_without_baseline"] = out["training"] + 2 * out["one_evaluation"]
    return out


def _group_sizes(cfg) -> List[int]:
    """6 and 12 (the choice to make on a T4), the config's own group size, and
    the pass@k sample count (its sampling time is the cost of pass@k)."""
    return sorted({6, 12, cfg.algorithm.group_size} | ({cfg.evaluation.k} - {0}))


def _precision(cfg, policy=None) -> str:
    """"4-bit", or the dtype most frozen weights actually loaded in (which depends
    on ``model.dtype`` and, for "auto", on the library version)."""
    if cfg.model.load_in_4bit and cfg.model.loader == "hf_lora":
        return "4-bit"
    if policy is None:
        return "unquantised"
    return f"unquantised {frozen_dtype(policy.model)}"


DIAGNOSE_KEYS = ("experiment.seed", "model", "task", "reward", "algorithm", "sampling",
                 "training", "evaluation")


def diagnose(cfg, *, questions: int = 4, eval_questions: int = 30, speed: bool = True,
             log: Callable = print,
             partial_path: Optional[Union[str, Path]] = None) -> Dict[str, object]:
    """Every measurement in the module docstring, section by section.

    With ``partial_path``, the report so far is saved there after each section,
    and a rerun with the same settings skips the sections already measured (the
    model is loaded only if a section still needs it). The file is deleted when
    the report is complete.
    """
    from .data import build_task
    task = build_task(cfg.task)
    fp = fingerprint_of(cfg, DIAGNOSE_KEYS, extra=dict(questions=questions,
                                                       eval_questions=eval_questions,
                                                       speed=speed))
    report: Dict[str, object] = {}
    if partial_path and Path(partial_path).exists():
        try:
            saved = load_json(partial_path)
        except (OSError, ValueError):
            saved = {}
        if saved.get("_fingerprint") == fp:
            report = saved["report"]
            log(f"[diagnose] resuming: {', '.join(k for k in report if k not in ('config',))} "
                f"already measured")
    if not report:
        report = dict(config=cfg.experiment.name, environment=environment())

    def done(section: str, value) -> None:
        report[section] = value
        if partial_path:
            save_json_atomic(dict(_fingerprint=fp, report=report), partial_path)

    hf = cfg.model.loader == "hf_lora"
    runs = report.setdefault("speed", {}) if speed else {}
    need_mine = ("model" not in report or "sampling_gap" not in report
                 or (eval_questions and "evaluation_decoding" not in report)
                 or (speed and "config" not in report.get("speed_runs", {})))
    if need_mine:
        set_seed(cfg.experiment.seed)
        policy = load_policy(cfg.model)
        log(f"[diagnose] {cfg.model.name} ({cfg.model.loader}, "
            f"{_precision(cfg, policy)} weights)")
        if "model" not in report:
            done("model", model_facts(policy))
        if "sampling_gap" not in report:
            done("sampling_gap", sampling_gap(policy, task, cfg, questions) if hf else
                 dict(skipped="needs a Hugging Face model"))
        if eval_questions and "evaluation_decoding" not in report:
            done("evaluation_decoding",
                 evaluation_decoding_effect(policy, task, cfg, eval_questions))
        if speed and "config" not in report.get("speed_runs", {}):
            label = _precision(cfg, policy)
            log(f"[diagnose] timing GRPO steps, {label} weights")
            runs[label] = step_speed(policy, task, cfg, _group_sizes(cfg))
            done("speed_runs", {**report.get("speed_runs", {}), "config": label})
        del policy
        _free_gpu()
    if speed:
        mine = runs[report["speed_runs"]["config"]]
        report["estimate_minutes"] = estimate_minutes(cfg, mine, report.get("evaluation_decoding"))
        if hf and torch.cuda.is_available() and "other" not in report["speed_runs"]:
            other = cfg.with_overrides({"model.load_in_4bit": not cfg.model.load_in_4bit})
            log(f"[diagnose] timing GRPO steps, {_precision(other)} weights")
            policy = load_policy(other.model)
            label = _precision(other, policy)
            runs[label] = step_speed(policy, task, other, _group_sizes(cfg))
            done("speed_runs", {**report["speed_runs"], "other": label})
            del policy
            _free_gpu()
    report.pop("speed_runs", None)
    if not speed:
        report.pop("speed", None)
    if partial_path:
        Path(partial_path).unlink(missing_ok=True)
    return report


def format_report(r: Dict[str, object]) -> str:
    env, m = r["environment"], r["model"]
    lines = [f"Environment: {env.get('device')} | CUDA {env.get('cuda')} | "
             + ", ".join(f"{k} {v}" for k, v in env["libraries"].items() if v),
             f"Model commit: {m.get('commit') or 'unknown'}   "
             f"(pin with --set model.revision=<commit> or in the config)",
             f"Parameter dtypes: {m.get('param_dtypes')}  lm_head: {m.get('lm_head_dtype')}",
             f"generation_config: {m.get('generation_config')}", ""]
    gap = r["sampling_gap"]
    if "skipped" in gap:
        lines.append(f"Sampling gap: skipped ({gap['skipped']})")
    else:
        lines += [f"Sampling gap ({'on-policy' if gap['on_policy'] else 'NOT on-policy'}; "
                  f"{gap['answer_tokens']} answer tokens; generate{gap['generate_kwargs']}):",
                  f"  TV(pi, q) mean {gap['tv_mean']:.4f}, p90 {gap['tv_p90']:.4f}; "
                  f"mass of pi cut off {gap['mass_cut_mean']:.4f} "
                  f"(> 10% on {gap['tokens_with_over_10pct_cut']:.1%} of tokens); "
                  f"KL(q||pi) {gap['kl_q_pi']:.4f} nats/token"]
    ev = r.get("evaluation_decoding")
    if ev:
        lines += ["", f"Greedy evaluation, first {ev['questions']} held-out questions "
                      f"(effective repetition penalty {ev['effective_repetition_penalty']}):"]
        for name in ("config", "plain greedy"):
            if name in ev:
                e = ev[name]
                lines.append(f"  {name:<13} strict {e['acc_strict']:.1%}  lenient "
                             f"{e['acc_overall']:.1%}  format {e['format']:.1%}  "
                             f"length {e['mean_len']:.0f} tok  {e['sec_per_question']:.1f} s/q")
    for prec, rows in (r.get("speed") or {}).items():
        lines += ["", f"GRPO step speed, {prec} weights:"]
        lines += [f"  G={x['group_size']:<3} {x['sec_per_step']:.1f} s/step  "
                  f"({x['sec_per_rollout']:.1f} s sampling)  "
                  f"{x['tokens_per_sec']:.0f} tok/s  {x['mean_answer_tokens']:.0f} tok/answer  "
                  f"peak {x['peak_memory_gb'] if x['peak_memory_gb'] is not None else 'n/a'} GB"
                  for x in rows]
    est = r.get("estimate_minutes")
    if est:
        lines += ["", "Estimated minutes for `grpo run` of this config: "
                  + ", ".join(f"{k.replace('_', ' ')} {v:.0f}" for k, v in est.items())
                  + " (upper bounds when questions are batched: timed one question per call)"]
    return "\n".join(lines)
