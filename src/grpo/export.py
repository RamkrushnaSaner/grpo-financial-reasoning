"""Export a trained run in the standard Hugging Face formats (TECH_DEBT C4).

``adapter.pt`` holds the raw LoRA tensors, which only ``Policy.load_adapter``
reads. ``grpo export RUN_DIR`` writes the same weights as a peft adapter
(``adapter_config.json`` + ``adapter_model.safetensors``, with the tokenizer), so
that the usual two lines load it::

    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=...)
    model = PeftModel.from_pretrained(base, "RUN_DIR/export/adapter")

and, with ``--merged``, as a standalone model with the adapter folded into the
weights (``AutoModelForCausalLM.from_pretrained("RUN_DIR/export/merged")``).

The export then checks itself: it reloads what it wrote the way anyone else would
(the base model from the hub, plus the files) and compares next-token logits and
greedy answers on held-out questions with the policy that trained it. The adapter
must give the same logits; the merged model changes the arithmetic (W + BA instead
of W x + B(A x)), so it must agree to within ``MERGED_TOLERANCE`` and give the same
greedy answers.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch

from .utils import file_sha256, load_json, save_json_atomic

ADAPTER_TOLERANCE = 1e-5     # max |logit difference|: the same weights, reloaded
MERGED_TOLERANCE = 1e-3      # the adapter folded into the weights: rounding only


def _questions(cfg, tokenizer, n: int) -> List[dict]:
    """The first ``n`` held-out questions: index, chat messages and prompt ids."""
    from .algorithm import build_prompt_ids
    from .data import build_task

    class _Tok:                         # build_prompt_ids takes a policy-like object
        def __init__(self, tok):
            self.tokenizer, self.device = tok, torch.device("cpu")

    task = build_task(cfg.task)
    out = []
    for i in task.heldout_indices()[:n]:
        messages = task.messages(task[i])
        out.append(dict(index=i, messages=messages,
                        ids=build_prompt_ids(_Tok(tokenizer), messages)))
    return out


def _compare(reference, candidate, questions: List[dict], greedy_kw: dict,
             tokenizer) -> Dict[str, object]:
    """Largest next-token logit difference over every prompt position, whether greedy
    decoding (as the evaluation decodes one question) gives the same answer tokens, and
    the reference's answers."""
    worst, same, answers = 0.0, [], []
    for q in questions:
        ids_r = q["ids"].to(next(reference.parameters()).device)
        ids_c = q["ids"].to(next(candidate.parameters()).device)
        with torch.no_grad():
            a = reference(ids_r).logits.float().cpu()
            b = candidate(ids_c).logits.float().cpu()
            worst = max(worst, float((a - b).abs().max()))
            ga = reference.generate(ids_r, **greedy_kw).cpu()
            gb = candidate.generate(ids_c, **greedy_kw).cpu()
        same.append(bool(ga.shape == gb.shape and torch.equal(ga, gb)))
        answers.append(tokenizer.decode(ga[0, ids_r.shape[1]:], skip_special_tokens=True))
    return dict(max_abs_logit_diff=worst, same_greedy=sum(same), prompts=len(same),
                answers=answers)


def export_run(run_dir, out_dir=None, merged: bool = False, verify: bool = True,
               n_check: int = 4, log=print) -> dict:
    """Write ``out_dir/adapter`` (and ``out_dir/merged``) and ``out_dir/export.json``.
    Raises if the run is not a trained Hugging Face run or a check fails."""
    from .config import from_dict
    from .model import load_base_model, load_policy
    from .training import load_trained

    run_dir = Path(run_dir)
    if not (run_dir / "train.json").exists() or not (run_dir / "adapter.pt").exists():
        raise ValueError(f"no finished run in {run_dir} (train.json and adapter.pt)")
    train = load_json(run_dir / "train.json")
    cfg = from_dict(train["config"])
    if cfg.model.loader != "hf_lora":
        raise ValueError(f"only Hugging Face runs can be exported (model.loader is "
                         f"{cfg.model.loader!r})")
    if merged and cfg.model.load_in_4bit:
        raise ValueError("merging into 4-bit weights would round the adapter away; export the "
                         "adapter alone, or retrain with model.load_in_4bit: false")
    try:
        from peft import PeftModel
    except ImportError as e:
        raise ValueError(f"grpo export needs transformers and peft (pip install -e '.[train]'): "
                         f"{e}") from None
    out = Path(out_dir) if out_dir else run_dir / "export"
    at = f" at revision {cfg.model.revision}" if cfg.model.revision else ""
    log(f"loading {cfg.model.name}{at} and the adapter of {run_dir}")
    policy = load_policy(cfg.model)
    if load_trained(policy, run_dir) is None or not policy.is_trained():
        raise ValueError(f"the adapter in {run_dir} could not be loaded, or is untrained")
    policy.model.eval()
    peft_cfg = policy.model.peft_config["default"]
    peft_cfg.base_model_name_or_path = cfg.model.name
    peft_cfg.revision = cfg.model.revision
    adapter_dir = out / "adapter"
    policy.model.save_pretrained(str(adapter_dir), safe_serialization=True)
    policy.tokenizer.save_pretrained(str(adapter_dir))
    record = dict(run_dir=str(run_dir), base_model=cfg.model.name, revision=cfg.model.revision,
                  dtype=cfg.model.dtype, load_in_4bit=cfg.model.load_in_4bit,
                  training_fingerprint=train.get("fingerprint"),
                  adapter_sha256=file_sha256(run_dir / "adapter.pt"),
                  adapter=str(adapter_dir),
                  files=sorted(p.name for p in adapter_dir.iterdir()))
    from .algorithm.rollout import decoding_kwargs
    greedy_kw = dict(decoding_kwargs(cfg.evaluation.decoding, sample=False),
                     pad_token_id=policy.tokenizer.pad_token_id)
    questions = _questions(cfg, policy.tokenizer, n_check) if verify else []
    if verify:
        log("checking: reloading the exported adapter onto a fresh base model")
        reloaded = PeftModel.from_pretrained(load_base_model(cfg.model), str(adapter_dir)).eval()
        check = _compare(policy.model, reloaded, questions, greedy_kw, policy.tokenizer)
        answers = check.pop("answers")
        record["adapter_check"] = check
        # what anyone can rerun with transformers + peft alone, and must get the same
        record["greedy_settings"] = greedy_kw
        record["questions"] = [dict(index=q["index"], messages=q["messages"], answer=a)
                               for q, a in zip(questions, answers, strict=True)]
        del reloaded
        if (check["max_abs_logit_diff"] > ADAPTER_TOLERANCE
                or check["same_greedy"] < len(questions)):
            raise RuntimeError(f"the exported adapter does not reproduce the policy: {check}")
    if merged:
        log("merging the adapter into the base weights")
        model = PeftModel.from_pretrained(load_base_model(cfg.model), str(adapter_dir))
        model = model.merge_and_unload().eval()
        merged_dir = out / "merged"
        model.save_pretrained(str(merged_dir), safe_serialization=True)
        policy.tokenizer.save_pretrained(str(merged_dir))
        record["merged"] = str(merged_dir)
        if verify:
            from transformers import AutoModelForCausalLM
            del model
            kwargs = {"dtype": getattr(torch, cfg.model.dtype)} if cfg.model.dtype != "auto" else {}
            if torch.cuda.is_available():
                kwargs["device_map"] = "auto"
            model = AutoModelForCausalLM.from_pretrained(str(merged_dir), **kwargs).eval()
            check = _compare(policy.model, model, questions, greedy_kw, policy.tokenizer)
            check.pop("answers")
            record["merged_check"] = check
            if (check["max_abs_logit_diff"] > MERGED_TOLERANCE
                    or check["same_greedy"] < len(questions)):
                raise RuntimeError(f"the merged model does not reproduce the policy: {check}")
        del model
    save_json_atomic(record, out / "export.json")
    log(f"exported to {out}"
        + (f" (checked on {len(questions)} held-out questions)" if verify else ""))
    return record
