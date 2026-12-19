"""Load an export from ``grpo export`` with nothing but transformers + peft (no code
from this project) and check that it answers the held-out questions recorded in
``export.json`` exactly as the trained policy did.

    python tools/check_export.py EXPORT_DIR [--json OUT]

This is how anyone else would use the result: the base model from the hub at the
recorded revision, the adapter on top (and, if exported, the merged model on its
own), the question through the tokenizer's chat template, greedy decoding with the
recorded settings. Exit status: 0 every answer identical, 1 not, 2 nothing to check.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _load_kwargs(rec: dict) -> dict:
    import torch
    kwargs: dict = {}
    if rec.get("dtype") and rec["dtype"] != "auto":
        kwargs["dtype"] = getattr(torch, rec["dtype"])
    if rec.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    if rec.get("load_in_4bit") or torch.cuda.is_available():
        kwargs["device_map"] = "auto"
    return kwargs


def answers(model, tokenizer, questions: list, greedy: dict) -> list:
    import torch
    out = []
    for q in questions:
        text = tokenizer.apply_chat_template(q["messages"], tokenize=False,
                                             add_generation_prompt=True)
        ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
        with torch.no_grad():
            gen = model.generate(ids, **greedy)
        out.append(tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export_dir")
    ap.add_argument("--json", help="write the result here as JSON")
    args = ap.parse_args(argv)
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    d = Path(args.export_dir)
    rec = json.loads((d / "export.json").read_text())
    questions = rec.get("questions") or []
    if not questions:
        print("nothing to check: export.json records no questions (exported with --no-verify?)")
        return 2
    tokenizer = AutoTokenizer.from_pretrained(str(d / "adapter"))
    expected = [q["answer"] for q in questions]
    result = dict(export_dir=str(d), questions=len(questions))
    kwargs = _load_kwargs(rec)
    base_kwargs = {**kwargs, **({"revision": rec["revision"]} if rec.get("revision") else {})}
    base = AutoModelForCausalLM.from_pretrained(rec["base_model"], **base_kwargs)
    model = PeftModel.from_pretrained(base, str(d / "adapter")).eval()
    got = answers(model, tokenizer, questions, rec["greedy_settings"])
    result["adapter_same"] = sum(a == b for a, b in zip(got, expected, strict=True))
    result["adapter_answers"] = got
    del model, base
    if (d / "merged").exists():
        model = AutoModelForCausalLM.from_pretrained(str(d / "merged"), **kwargs).eval()
        got = answers(model, tokenizer, questions, rec["greedy_settings"])
        result["merged_same"] = sum(a == b for a, b in zip(got, expected, strict=True))
        del model
    ok = all(result[k] == len(questions) for k in ("adapter_same", "merged_same") if k in result)
    result["identical"] = ok
    for q, a in zip(questions, result["adapter_answers"], strict=True):
        print(f"question {q['index']}: {'same' if a == q['answer'] else 'DIFFERENT'} | "
              f"{a.strip()[:100]!r}")
    print(f"adapter (transformers + peft): {result['adapter_same']} of {len(questions)} answers "
          "identical to the trained policy's"
          + (f"; merged model: {result['merged_same']} of {len(questions)}"
             if "merged_same" in result else ""))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
