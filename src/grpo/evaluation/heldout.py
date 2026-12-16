"""Held-out evaluation: greedy accuracy, format compliance and pass@k, with one
record per question so before/after comparisons can be paired.

Greedy for evaluation, sampled for training. Training samples to explore;
evaluation takes the argmax to measure what the policy believes. (One early
run showed sampled accuracy 5.8% -> 20% while greedy stayed flat: the
"improvement" was luck in which questions were drawn.)
"""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
import torch

from ..algorithm import build_prompt_ids, decoding_kwargs, true_lengths
from ..stats import pass_at_k
from ..utils import load_json, rng_state, save_json_atomic, set_rng_state, set_seed


def greedy_answers(policy, prompts: List[torch.Tensor], greedy_kw: dict) -> List[Tuple[str, int]]:
    """(text, generated tokens) for each prompt (``[1, L]`` ids), in one ``generate`` call.

    One prompt is generated exactly as the original one-at-a-time evaluation did. Several
    are LEFT-padded with the pad token and masked, so every answer starts right after its
    own prompt; a row's answer ends at its first stop token (included in the count, as
    ``generate`` includes it for a single prompt), and the padding ``generate`` appends to
    rows that stopped early is not part of it.
    """
    tok = policy.tokenizer
    if len(prompts) == 1:
        plen = prompts[0].shape[1]
        with torch.no_grad():
            out = policy.model.generate(prompts[0], pad_token_id=tok.pad_token_id, **greedy_kw)
        return [(tok.decode(out[0, plen:], skip_special_tokens=True), int(out.shape[1] - plen))]
    ids, mask, width = _left_pad(prompts, tok.pad_token_id)
    with torch.no_grad():
        out = policy.model.generate(ids, attention_mask=mask, pad_token_id=tok.pad_token_id,
                                    **greedy_kw)
    ends = true_lengths(out, width, policy.stop_token_ids())
    return [(tok.decode(out[i, width:end], skip_special_tokens=True), int(end - width))
            for i, end in enumerate(ends)]


def sampled_answers(policy, prompts: List[torch.Tensor], k: int,
                    sample_kw: dict) -> List[List[str]]:
    """``k`` sampled answers for each prompt, all in one ``generate`` call.

    Each prompt's left-padded row is repeated ``k`` times, prompt by prompt (rows
    ``[p0, p0, ..., p1, p1, ...]``, expanded here rather than by
    ``num_return_sequences`` so the order is explicit), and every answer is cut at its
    first stop token, as in ``greedy_answers``.
    """
    tok = policy.tokenizer
    ids, mask, width = _left_pad(prompts, tok.pad_token_id)
    ids, mask = ids.repeat_interleave(k, dim=0), mask.repeat_interleave(k, dim=0)
    with torch.no_grad():
        out = policy.model.generate(ids, attention_mask=mask, pad_token_id=tok.pad_token_id,
                                    **sample_kw)
    ends = true_lengths(out, width, policy.stop_token_ids())
    texts = [tok.decode(out[i, width:end], skip_special_tokens=True) for i, end in enumerate(ends)]
    return [texts[j * k:(j + 1) * k] for j in range(len(prompts))]


def _left_pad(prompts: List[torch.Tensor], pad_id: int):
    """Prompts (``[1, L]`` ids) as one left-padded batch: ids, attention mask, width."""
    width = max(p.shape[1] for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=prompts[0].dtype,
                     device=prompts[0].device)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - p.shape[1]:] = p[0]
        mask[i, width - p.shape[1]:] = 1
    return ids, mask, width


def sample_stats(task, sample: dict, texts: List[str]) -> dict:
    """What a question's sampled answers add to its record.

    ``n_correct``/``pass_at_1``/``pass_at_k`` are lenient (with the parser fallback), as
    before; ``n_correct_strict``/``pass_at_1_strict``/``pass_at_k_strict`` count only
    answers that are correct AND in the ``Answer: <number>`` format, the primary metric.
    ``samples_strict`` keeps each answer's strict verdict in order, so the score from
    the first ``k' < k`` samples can be computed later (``grpo.stats.question_scores``).
    """
    k = len(texts)
    c = int(sum(bool(task.is_correct(t, sample)) for t in texts))
    strict = [int(bool(task.is_correct_strict(t, sample))) for t in texts]
    cs = sum(strict)
    return dict(n_correct=c, pass_at_1=pass_at_k(k, c, 1), pass_at_k=pass_at_k(k, c, k),
                n_correct_strict=cs, pass_at_1_strict=pass_at_k(k, cs, 1),
                pass_at_k_strict=pass_at_k(k, cs, k), samples_strict=strict)


def evaluate(policy, task, cfg, *, n: Optional[int] = None, k: Optional[int] = None,
             show: Optional[int] = None, log: Callable = print,
             progress_path: Optional[Union[str, Path]] = None, fingerprint: str = "") -> dict:
    """Evaluate the policy on the first ``n`` held-out questions.

    Returns summary metrics (``acc_strict``, the primary metric; ``acc_overall``,
    lenient; ``acc_<subgroup>``, ``n_<subgroup>``, ``format``, ``mean_len``,
    ``pass@1``, ``pass@k`` and their strict versions ``pass@1_strict``,
    ``pass@k_strict``) plus ``records``: one dict per question (index, subgroup,
    correct, correct_strict, format, tokens, text and, for the first
    ``evaluation.k_questions`` questions with k > 0, the counts of ``sample_stats``).
    ``pass@1_strict`` is the sampled strict accuracy: the share of the policy's own
    samples that are strictly correct, averaged over questions.

    Decoding comes from ``evaluation.decoding``, never from training's
    ``sampling``, so changing how training explores cannot move the yardstick.
    Sampling for pass@k is seeded with ``evaluation.seed`` at the start, so the
    sampled numbers do not depend on how much randomness was used before, nor on
    the training seed. With ``evaluation.batch_size`` > 1, greedy answers are batched
    and so are samples (``batch_size // k`` questions per call); the draws are then
    another reproducible sample of the same distribution, not those of batch size 1.

    With ``progress_path``, the records and the RNG state are saved there every
    ``evaluation.save_every`` questions; an interrupted evaluation with the same
    ``fingerprint``, ``n`` and ``k`` resumes after the last saved question and
    ends with the records an uninterrupted one would have. The file is deleted
    when the evaluation finishes.
    """
    n = cfg.evaluation.n if n is None else n
    k = cfg.evaluation.k if k is None else k
    show = cfg.evaluation.show if show is None else show
    k_n = cfg.evaluation.k_questions or n
    if k:
        set_seed(cfg.evaluation.seed)
    policy.model.eval()
    tok, dec = policy.tokenizer, cfg.evaluation.decoding
    greedy_kw = decoding_kwargs(dec, sample=False)
    sample_kw = decoding_kwargs(dec, sample=True)
    every = cfg.evaluation.save_every if progress_path else 0
    key = dict(fingerprint=fingerprint, n=n, k=k, k_questions=k_n)
    records, seconds_before = [], 0.0
    if every and Path(progress_path).exists():
        try:
            saved = load_json(progress_path)
        except (OSError, ValueError):
            saved = {}
            log(f"WARNING {progress_path} is unreadable: evaluating from the start")
        if saved.get("key") == key:
            records, seconds_before = saved["records"], saved["seconds"]
            set_rng_state(saved["rng"])
            log(f"resumed evaluation after question {len(records)}/{n}")
    t0 = time.perf_counter()
    indices, bs = list(task.eval_indices(n)), cfg.evaluation.batch_size
    start = len(records)
    while start < len(indices):
        # Batches are fixed blocks counted from question 0, and progress is saved only at
        # their ends, so a resumed evaluation batches exactly as an uninterrupted one.
        end = min((start // bs + 1) * bs, len(indices))
        samples = [task[idx] for idx in indices[start:end]]
        prompts = [build_prompt_ids(policy, task.messages(s)) for s in samples]
        answers = greedy_answers(policy, prompts, greedy_kw)
        drawn = {}
        if k and bs > 1:
            # Several questions' samples per call: batch_size answers at most, so
            # batch_size // k questions. The random numbers come from the evaluation's
            # seeded stream in order, so the draws are reproducible and resumable, but
            # they are not the draws of one question per call (batch size 1).
            per_call = max(1, bs // k)
            for s0 in range(start, min(end, k_n), per_call):
                s1 = min(s0 + per_call, end, k_n)
                drawn.update(zip(range(s0, s1), sampled_answers(
                    policy, prompts[s0 - start:s1 - start], k, sample_kw), strict=True))
        for j, idx, s, pids, (text, n_tokens) in zip(range(start, end), indices[start:end],
                                                     samples, prompts, answers, strict=True):
            rec = dict(index=int(idx), subgroup=task.subgroup(s),
                       correct=bool(task.is_correct(text, s)),
                       correct_strict=bool(task.is_correct_strict(text, s)),
                       format=bool(task.follows_format(text)),
                       tokens=n_tokens, text=text)
            if k and j < k_n:
                if bs == 1:                     # per question, in order: the original draws
                    plen = pids.shape[1]
                    with torch.no_grad():
                        sm = policy.model.generate(pids, num_return_sequences=k,
                                                   pad_token_id=tok.pad_token_id, **sample_kw)
                    drawn[j] = [tok.decode(sm[i, plen:], skip_special_tokens=True)
                                for i in range(k)]
                rec.update(sample_stats(task, s, drawn[j]))
            records.append(rec)
            if j < show:
                log(f"  [{s['question'][:44]}... gt={s.get('answer')}]\n  {text[:170]}")
        if every and end // every > start // every and end < n:
            elapsed = seconds_before + time.perf_counter() - t0
            save_json_atomic(dict(key=key, records=records, rng=rng_state(), seconds=elapsed),
                             progress_path)
            log(f"  evaluated {end}/{n} questions ({elapsed / 60:.1f} min)")
        start = end
    if every:
        Path(progress_path).unlink(missing_ok=True)
    return summarize_records(records, k, eval_sec=seconds_before + time.perf_counter() - t0)


def summarize_records(records: list, k: int, eval_sec: float = 0.0) -> dict:
    by_group = defaultdict(list)
    for r in records:
        by_group[r["subgroup"]].append(r["correct"])
    out = {f"acc_{g}": float(np.mean(v)) for g, v in sorted(by_group.items())}
    out.update({f"n_{g}": len(v) for g, v in sorted(by_group.items())})
    out["acc_overall"] = float(np.mean([r["correct"] for r in records]))
    if all("correct_strict" in r for r in records):
        out["acc_strict"] = float(np.mean([r["correct_strict"] for r in records]))
    out["format"] = float(np.mean([r["format"] for r in records]))
    out["mean_len"] = float(np.mean([r["tokens"] for r in records]))
    out["n"] = len(records)
    out["k"] = k
    out["eval_sec"] = eval_sec
    sampled = [r for r in records if "pass_at_k" in r]
    if k and sampled:
        out["pass@1"] = float(np.mean([r["pass_at_1"] for r in sampled]))
        out[f"pass@{k}"] = float(np.mean([r["pass_at_k"] for r in sampled]))
        out["n_sampled"] = len(sampled)
        if all("pass_at_1_strict" in r for r in sampled):
            out["pass@1_strict"] = float(np.mean([r["pass_at_1_strict"] for r in sampled]))
            out[f"pass@{k}_strict"] = float(np.mean([r["pass_at_k_strict"] for r in sampled]))
    out["records"] = records
    return out
