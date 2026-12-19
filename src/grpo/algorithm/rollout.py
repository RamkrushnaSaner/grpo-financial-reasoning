"""Model-facing primitives: prompts in, sampled answers and log-probabilities out."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import torch


def build_prompt_ids(policy, messages: List[dict]) -> torch.Tensor:
    """Chat-template the messages and return input ids on the policy's device."""
    text = policy.tokenizer.apply_chat_template(messages, tokenize=False,
                                                add_generation_prompt=True)
    return policy.tokenizer(text, return_tensors="pt").input_ids.to(policy.device)


def decoding_kwargs(decoding, *, sample: bool) -> Dict[str, object]:
    """Keyword arguments for ``model.generate`` that fully determine decoding.

    ``decoding`` is a ``SamplingConfig``. Every setting is passed explicitly:
    Hugging Face fills in whatever a call leaves out from the model's own
    ``generation_config`` (Qwen2.5-Instruct ships top-k and a repetition
    penalty, which apply to greedy decoding too), so leaving a setting out is
    not the same as switching it off. ``inherit_model_defaults`` reproduces the
    calls made before v2.1 exactly: temperature and top-p only.
    """
    kw: Dict[str, object] = dict(max_new_tokens=decoding.max_new_tokens, do_sample=sample)
    if decoding.inherit_model_defaults:
        if sample:
            kw.update(temperature=decoding.temperature, top_p=decoding.top_p)
        return kw
    kw["repetition_penalty"] = decoding.repetition_penalty
    if sample:
        kw.update(temperature=decoding.temperature, top_p=decoding.top_p, top_k=decoding.top_k)
    return kw


def left_pad(prompts: List[torch.Tensor], pad_id: int):
    """Prompts (``[1, L]`` ids) as one left-padded batch: ids, attention mask, width.
    Left, so every row's continuation starts right after its own prompt."""
    width = max(p.shape[1] for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=prompts[0].dtype,
                     device=prompts[0].device)
    mask = torch.zeros_like(ids)
    for i, p in enumerate(prompts):
        ids[i, width - p.shape[1]:] = p[0]
        mask[i, width - p.shape[1]:] = 1
    return ids, mask, width


def generate_groups(policy, prompts: List[torch.Tensor], group_size: int,
                    sampling) -> List[Tuple[torch.Tensor, int]]:
    """Several questions' groups in ONE ``generate`` call: the prompts left-padded and
    masked, each row repeated ``group_size`` times, question by question.

    Each group comes back in the one-question layout of ``generate_group``: its own
    prompt without padding, then the answers, cut to the group's longest answer. So
    lengths, masks and log-probabilities downstream are computed exactly as for one
    question. One prompt is generated exactly as ``generate_group`` does.
    """
    if len(prompts) == 1:
        return [generate_group(policy, prompts[0], group_size, sampling)]
    pad = policy.tokenizer.pad_token_id
    ids, mask, width = left_pad(prompts, pad)
    ids = ids.repeat_interleave(group_size, dim=0)
    mask = mask.repeat_interleave(group_size, dim=0)
    policy.model.eval()
    with torch.no_grad():
        out = policy.model.generate(ids, attention_mask=mask, pad_token_id=pad,
                                    **decoding_kwargs(sampling, sample=True))
    stop_ids = policy.stop_token_ids()
    groups = []
    for j, p in enumerate(prompts):
        plen = p.shape[1]
        rows = out[j * group_size:(j + 1) * group_size, width - plen:]   # drop the padding
        end = max(true_lengths(rows, plen, stop_ids))
        groups.append((rows[:, :end].contiguous(), plen))
    return groups


def generate_group(policy, prompt_ids: torch.Tensor, group_size: int,
                   sampling) -> Tuple[torch.Tensor, int]:
    """Sample the whole group in ONE batched call (generation is most of the
    wall-clock). Sampling is the only source of variety within a group, and with
    the default ``sampling`` it draws from the policy's own distribution, which
    the GRPO loss assumes (on-policy)."""
    policy.model.eval()
    with torch.no_grad():
        out = policy.model.generate(
            prompt_ids, num_return_sequences=group_size,
            pad_token_id=policy.tokenizer.pad_token_id,
            **decoding_kwargs(sampling, sample=True))
    return out, prompt_ids.shape[1]


def true_lengths(seqs: torch.Tensor, plen: int,
                 stop_ids: Union[int, Iterable[int]]) -> List[int]:
    """Full length of each sequence: up to and INCLUDING its first stop token
    after the prompt (stopping is a behaviour to be scored), or the whole row if
    it never stopped. Accepts every stop id the model uses: a sequence that ends
    on a second stop token (which may equal the pad token) must not be treated
    as running into its padding."""
    stop = torch.tensor(sorted({stop_ids} if isinstance(stop_ids, int) else set(stop_ids)),
                        device=seqs.device)
    lengths = []
    for row in seqs:
        hit = torch.isin(row[plen:], stop).nonzero()
        lengths.append(plen + (hit[0].item() + 1 if len(hit) else len(row) - plen))
    return lengths


def stopped(seqs: torch.Tensor, plen: int, stop_ids: Union[int, Iterable[int]]) -> List[bool]:
    """Whether each answer ended on a stop token. False means it was cut off at
    ``max_new_tokens``: a truncated answer usually loses its ``Answer:`` line and
    scores zero, which looks like a reasoning failure unless it is counted."""
    stop = torch.tensor(sorted({stop_ids} if isinstance(stop_ids, int) else set(stop_ids)),
                        device=seqs.device)
    return [bool(torch.isin(row[plen:], stop).any()) for row in seqs]


def completion_mask(G: int, T: int, plen: int, lengths: Sequence[int],
                    device=None) -> torch.Tensor:
    """mask[i, plen-1 : L_i-1] = 1.

    Output position t scores token t+1, so answer tokens x[plen..L-1] are
    scored at positions plen-1..L-2. Starting at ``plen`` (the natural-looking
    choice) silently drops the FIRST generated token from every gradient.
    """
    m = torch.zeros(G, T - 1, device=device)
    for i, L in enumerate(lengths):
        m[i, plen - 1:L - 1] = 1.0
    return m


def per_token_logps(policy, seqs: torch.Tensor, use_adapter: bool = True, chunk: int = 1,
                    requires_grad: bool = False, with_entropy: bool = False):
    """log p(x[t+1] | x[<=t]) at every position, shape [B, T-1].

    Chunked because the memory hog is the logits, not the weights: [G, T,
    152k vocab] in fp32 would not fit a T4. ``use_adapter=False`` scores with
    the REFERENCE policy via ``policy.use_base()`` (explicit tensor swap,
    re-enterable). ``with_entropy=True`` also returns the entropy of the
    next-token distribution at every position (same shape), from the same pass.
    """
    grad_ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    state_ctx = nullcontext() if use_adapter else policy.use_base()
    pad_id = policy.tokenizer.pad_token_id if policy.tokenizer is not None else -1
    outs, ents = [], []
    with state_ctx:
        for i in range(0, seqs.shape[0], chunk):
            b = seqs[i:i + chunk]
            attn = (b != pad_id).long()
            with grad_ctx:
                logits = policy.model(b, attention_mask=attn).logits[:, :-1]
                lp = torch.log_softmax(logits.float(), dim=-1)
                outs.append(lp.gather(2, b[:, 1:].unsqueeze(-1)).squeeze(-1))
                if with_entropy:
                    with torch.no_grad():               # telemetry: no graph, even in a grad pass
                        ents.append(-(lp.exp() * lp).sum(-1))
    logps = torch.cat(outs, 0)
    return (logps, torch.cat(ents, 0)) if with_entropy else logps
