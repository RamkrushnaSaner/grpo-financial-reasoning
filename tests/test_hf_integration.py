"""The REAL Hugging Face + peft code path (``model.loader: hf_lora``) on a tiny,
randomly initialised Qwen2 model built locally: no download, no GPU.

What it covers that the tiny stand-in cannot: AutoTokenizer chat templates,
AutoModelForCausalLM loading, peft LoRA injection and state-dict keys, HF
``generate`` with groups, two stop tokens where one equals the pad token, and
adapter swapping for the reference policy. What it cannot cover: 4-bit
quantisation (bitsandbytes needs a GPU) and real Qwen weights.

Skipped when transformers/peft are not installed (``pip install -e ".[train]"``).
"""
import json

import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

from conftest import tiny_config  # noqa: E402

from grpo.experiment import run_pipeline  # noqa: E402
from grpo.model import load_policy  # noqa: E402

CHAT_TEMPLATE = ("{% for m in messages %}{{'<|im_start|>' + m['role'] + '\n' + m['content'] + "
                 "'<|im_end|>\n'}}{% endfor %}{% if add_generation_prompt %}"
                 "{{'<|im_start|>assistant\n'}}{% endif %}")
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


@pytest.fixture(scope="module")
def tiny_qwen(tmp_path_factory):
    """A 2-layer Qwen2 with a byte-level BPE tokenizer, Qwen-style special tokens
    and a generation config that stops on BOTH <|im_end|> and <|endoftext|>,
    where <|endoftext|> is also the pad token: the harder case for stop handling
    (check the real model's ``generation_config.eos_token_id`` on a GPU run)."""
    from transformers import (
        GenerationConfig,
        PreTrainedTokenizerFast,
        Qwen2Config,
        Qwen2ForCausalLM,
    )

    d = tmp_path_factory.mktemp("tiny_qwen")
    bpe = tokenizers.ByteLevelBPETokenizer()
    corpus = ["Revenue was $5.0B and profit was $1.2B. Answer: 23.5 Growth = (2.0 - 1.6) / 1.6",
              "What was the operating margin in percent? Final answer: 8.7 total quarters"] * 20
    bpe.train_from_iterator(corpus, vocab_size=400, special_tokens=SPECIAL)
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<|im_end|>",
                                  pad_token="<|endoftext|>")
    tok.chat_template = CHAT_TEMPLATE
    tok.save_pretrained(d)
    eos, pad = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    import torch
    torch.manual_seed(0)                            # the same random model in every run
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        tie_word_embeddings=True, eos_token_id=eos, pad_token_id=pad))
    model.generation_config = GenerationConfig(eos_token_id=[eos, pad], pad_token_id=pad)
    model.save_pretrained(d)
    return str(d), eos, pad


def _cfg(tmp_path, name):
    return tiny_config(tmp_path,
                       model=dict(loader="hf_lora", name=name, load_in_4bit=False, lora_r=4,
                                  lora_alpha=8, target_modules=["q_proj", "v_proj"]),
                       sampling=dict(max_new_tokens=8), training=dict(steps=2, window=1),
                       evaluation=dict(n=2, k=2, probes=True))


def test_hf_lora_policy_has_lora_state_and_both_stop_tokens(tiny_qwen, tmp_path):
    name, eos, pad = tiny_qwen
    policy = load_policy(_cfg(tmp_path, name).model)
    assert policy.initial_lora and not policy.is_trained()
    assert all("lora_" in k for k in policy.initial_lora)
    assert policy.stop_token_ids() == sorted({eos, pad})


def test_full_pipeline_on_the_hf_code_path(tiny_qwen, tmp_path):
    name, _, _ = tiny_qwen
    out = run_pipeline(_cfg(tmp_path, name))
    run_dir = tmp_path / "results" / "t"
    assert out["policy"].is_trained()
    for f in ("adapter.pt", "train.json", "eval_after.json", "comparison.json", "probes.json",
              "report.md"):
        assert (run_dir / f).exists(), f
    train = json.loads((run_dir / "train.json").read_text())
    assert len(train["history"]["kl"]) == 2
    assert all(len(t) >= 0 for t in train["samples"].values())


# ------------------------------------------------------------- on-policy decoding
# Qwen2.5-Instruct's generation_config sets top_k and a repetition penalty, and
# Hugging Face applies any setting a generate call leaves out. These tests give the
# tiny model "polluted" defaults and check that our decoding ignores them.
POLLUTED = dict(do_sample=True, top_k=1, top_p=0.5, temperature=0.3, repetition_penalty=50.0)


def _decode_all(policy, cfg, pids):
    import torch

    from grpo.algorithm import decoding_kwargs, generate_group
    torch.manual_seed(0)
    sampled, _ = generate_group(policy, pids, 6, cfg.sampling)
    greedy = policy.model.generate(pids, pad_token_id=policy.tokenizer.pad_token_id,
                                   **decoding_kwargs(cfg.evaluation.decoding, sample=False))
    return sampled, greedy


def _prompt(policy):
    from grpo.algorithm import build_prompt_ids
    return build_prompt_ids(policy, [{"role": "user", "content": "Revenue was $5.0B. Answer:"}])


def test_decoding_ignores_the_models_own_generation_defaults(tiny_qwen, tmp_path):
    import torch
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name)
    policy = load_policy(cfg.model)
    pids = _prompt(policy)
    clean = _decode_all(policy, cfg, pids)
    gc = policy.model.generation_config
    for k, v in POLLUTED.items():
        setattr(gc, k, v)
    polluted = _decode_all(policy, cfg, pids)
    assert torch.equal(clean[0], polluted[0]), "training rollouts picked up model defaults"
    assert torch.equal(clean[1], polluted[1]), "greedy evaluation picked up model defaults"
    assert len({tuple(r.tolist()) for r in polluted[0]}) > 1, "the group should vary"


def test_legacy_decoding_inherits_the_models_defaults(tiny_qwen, tmp_path):
    """inherit_model_defaults reproduces the pre-v2.1 call: with the model's top_k = 1,
    every sample in the group collapses to the same answer."""
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name).with_overrides({"sampling.inherit_model_defaults": True})
    policy = load_policy(cfg.model)
    policy.model.generation_config.top_k = 1
    sampled, _ = _decode_all(policy, cfg, _prompt(policy))
    assert len({tuple(r.tolist()) for r in sampled}) == 1


# ---------------------------------------------------------------- grpo diagnose
def test_sampling_gap_is_zero_on_policy_and_measures_inherited_filters(tiny_qwen, tmp_path):
    """generate's raw logits are the policy (what the loss scores); its scores are
    what it sampled from. With every filter off they are the same distribution;
    with the model's own top-k and repetition penalty inherited, they are not."""
    from grpo.data import build_task
    from grpo.diagnostics import sampling_gap
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name)
    policy = load_policy(cfg.model)
    task = build_task(cfg.task)
    gc = policy.model.generation_config
    gc.top_k, gc.repetition_penalty = 3, 1.3
    on = sampling_gap(policy, task, cfg, n_questions=2)
    assert on["on_policy"] and on["answer_tokens"] > 0
    assert on["tv_mean"] == pytest.approx(0, abs=1e-6)
    assert on["mass_cut_mean"] == 0 and on["kl_q_pi"] == pytest.approx(0, abs=1e-6)
    legacy = cfg.with_overrides({"sampling.inherit_model_defaults": True})
    off = sampling_gap(policy, task, legacy, n_questions=2)
    assert not off["on_policy"]
    assert off["mass_cut_mean"] > 0.5            # top-3 of a ~400-token random model
    assert off["tv_mean"] >= off["mass_cut_mean"] - 1e-6 and off["kl_q_pi"] > 0
    assert off["tokens_with_over_10pct_cut"] == pytest.approx(1.0)


def test_diagnose_reports_the_inherited_repetition_penalty(tiny_qwen, tmp_path):
    from grpo.data import build_task
    from grpo.diagnostics import evaluation_decoding_effect, model_facts
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name).with_overrides({"evaluation.decoding.inherit_model_defaults":
                                               True})
    policy = load_policy(cfg.model)
    policy.model.generation_config.repetition_penalty = 1.3
    assert model_facts(policy)["generation_config"]["repetition_penalty"] == 1.3
    eff = evaluation_decoding_effect(policy, build_task(cfg.task), cfg, n=2)
    assert eff["effective_repetition_penalty"] == 1.3
    assert {"config", "plain greedy"} <= set(eff)
    plain = evaluation_decoding_effect(policy, build_task(cfg.task), _cfg(tmp_path, name), n=2)
    assert "plain greedy" not in plain and plain["effective_repetition_penalty"] == 1.0


# ---------------------------------------------------------------- grpo precision
def test_model_dtype_reaches_the_frozen_weights(tiny_qwen, tmp_path):
    """The adapter stays float32 whatever the frozen weights are (peft upcasts it),
    so the optimizer never steps in half precision."""
    from grpo.experiment import weights_by_dtype
    name, _, _ = tiny_qwen
    for dtype in ("float16", "bfloat16", "float32"):
        policy = load_policy(_cfg(tmp_path, name).with_overrides({"model.dtype": dtype}).model)
        w = weights_by_dtype(policy.model)
        assert set(w["frozen"]) == {dtype} and set(w["trainable"]) == {"float32"}


def test_batched_evaluation_matches_one_at_a_time(tiny_qwen, tmp_path):
    """On the real Qwen2 code path, greedy answers generated in left-padded batches
    (prompts of different lengths, so padding and the attention mask matter) are the
    answers generated one question per call: same text, same token count, same order.
    (Stopping inside a batch is tested exactly in test_evaluation.py, and against the
    real model's one-at-a-time records on a T4: notebooks/batched_eval_t4.ipynb.)"""
    import torch

    from grpo.algorithm import build_prompt_ids
    from grpo.data import build_task
    from grpo.evaluation import evaluate
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name).with_overrides({"evaluation.n": 16, "evaluation.k": 0})
    policy, task = load_policy(cfg.model), build_task(cfg.task)
    with torch.no_grad():       # larger random weights: answers depend on the question
        for key, w in policy.model.named_parameters():
            if "layers" in key and "norm" not in key and "lora" not in key and w.dim() == 2:
                w.mul_(8)
    widths = {build_prompt_ids(policy, task.messages(task[i])).shape[1]
              for i in task.eval_indices(16)}
    assert len(widths) > 1                          # the batches really are padded
    ref = evaluate(policy, task, cfg, log=lambda *a: None)
    assert len({r["text"] for r in ref["records"]}) > 3    # a mix-up of rows would show
    for bs in (5, 16):
        out = evaluate(policy, task, cfg.with_overrides({"evaluation.batch_size": bs}),
                       log=lambda *a: None)
        assert [(r["text"], r["tokens"]) for r in out["records"]] == \
            [(r["text"], r["tokens"]) for r in ref["records"]], bs


def test_batched_samples_belong_to_their_own_question(tiny_qwen, tmp_path):
    """On the real Qwen2 path, batched sampling at a temperature near zero reproduces each
    question's greedy answer k times: the padding, the mask and the grouping of the k
    draws per question are right."""
    import torch

    from grpo.algorithm import build_prompt_ids, decoding_kwargs
    from grpo.data import build_task
    from grpo.evaluation.heldout import greedy_answers, sampled_answers
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name).with_overrides({"evaluation.decoding.temperature": 1e-4})
    policy, task = load_policy(cfg.model), build_task(cfg.task)
    with torch.no_grad():
        for key, w in policy.model.named_parameters():
            if "layers" in key and "norm" not in key and "lora" not in key and w.dim() == 2:
                w.mul_(8)
    prompts = [build_prompt_ids(policy, task.messages(task[i])) for i in task.eval_indices(6)]
    dec = cfg.evaluation.decoding
    greedy = [t for t, _ in greedy_answers(policy, prompts, decoding_kwargs(dec, sample=False))]
    assert len(set(greedy)) > 2                      # a mix-up of questions would show
    torch.manual_seed(0)
    drawn = sampled_answers(policy, prompts, 3, decoding_kwargs(dec, sample=True))
    assert drawn == [[g] * 3 for g in greedy]


def test_batched_training_rollouts_match_one_question_rollouts(tiny_qwen, tmp_path):
    """On the real Qwen2 path, training rollouts for several questions in one call
    (left-padded prompts of different lengths, real attention) come back exactly as each
    question's own rollouts at a temperature near zero: same tokens, same layout."""
    import torch

    from grpo.algorithm import build_prompt_ids, generate_group, generate_groups
    from grpo.data import build_task
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name).with_overrides({"sampling.temperature": 1e-4})
    policy, task = load_policy(cfg.model), build_task(cfg.task)
    with torch.no_grad():
        for key, w in policy.model.named_parameters():
            if "layers" in key and "norm" not in key and "lora" not in key and w.dim() == 2:
                w.mul_(8)
    prompts = [build_prompt_ids(policy, task.messages(task[i])) for i in task.schedule(5, 3)]
    assert len({p.shape[1] for p in prompts}) > 1                    # really padded
    alone = [generate_group(policy, p, 3, cfg.sampling) for p in prompts]
    together = generate_groups(policy, prompts, 3, cfg.sampling)
    for (a, pa), (b, pb) in zip(alone, together, strict=True):
        assert pa == pb and torch.equal(a, b)


def test_precision_study_measures_and_resumes(tiny_qwen, tmp_path, monkeypatch):
    import grpo.precision as pr
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name)
    partial = tmp_path / "p.json.partial"

    class Disconnect(Exception):
        pass
    real, calls = pr._update_speed, {"n": 0}

    def dies_second_time(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise Disconnect
        return real(*args, **kwargs)
    monkeypatch.setattr(pr, "_update_speed", dies_second_time)
    with pytest.raises(Disconnect):
        pr.precision_study(cfg, precisions=["float32", "bfloat16", "4bit"], questions=2,
                           eval_questions=3, log=lambda *a: None, partial_path=partial)
    monkeypatch.undo()
    loads = []
    real_load = pr.load_policy
    monkeypatch.setattr(pr, "load_policy", lambda m: loads.append(m.dtype) or real_load(m))
    r = pr.precision_study(cfg, precisions=["float32", "bfloat16", "4bit"], questions=2,
                           eval_questions=3, log=lambda *a: None, partial_path=partial)
    assert loads == ["bfloat16"]                                  # float32 was not redone
    f32, bf16 = r["precisions"]["float32"], r["precisions"]["bfloat16"]
    assert f32["logprob_drift_mean"] == 0 and f32["same_greedy_answers"] == 1.0
    assert bf16["logprob_drift_mean"] > 0 and bf16["weights"]["frozen"] == {
        "bfloat16": sum(bf16["weights"]["frozen"].values())}
    assert r["precisions"]["4bit"] == {"skipped": "4-bit weights need a GPU"}
    assert r["recommended"]["precision"] in ("float32", "bfloat16")
    assert "reference" not in r and not partial.exists()
    assert "Recommended:" in pr.format_precision_report(r)


def _trained_run(tiny_qwen, tmp_path):
    """A finished hf_lora run on the tiny Qwen2, trained with a high learning rate so
    the adapter is clearly non-zero."""
    from grpo.experiment import run_dir_for
    name, _, _ = tiny_qwen
    cfg = _cfg(tmp_path, name).with_overrides({"training.lr": 0.05, "evaluation.probes": False,
                                                "evaluation.n": 2, "evaluation.k": 0})
    run_pipeline(cfg)
    return run_dir_for(cfg), cfg


def test_export_writes_a_standard_peft_adapter_that_reproduces_the_policy(tiny_qwen, tmp_path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from grpo.export import export_run
    from grpo.training import load_trained
    run_dir, cfg = _trained_run(tiny_qwen, tmp_path)
    rec = export_run(run_dir, tmp_path / "out", merged=True, n_check=2, log=lambda *a: None)
    adapter = tmp_path / "out" / "adapter"
    expected = {"adapter_config.json", "adapter_model.safetensors", "tokenizer.json"}
    assert expected <= set(rec["files"])
    conf = json.loads((adapter / "adapter_config.json").read_text())
    assert conf["base_model_name_or_path"] == cfg.model.name and conf["r"] == cfg.model.lora_r
    assert rec["adapter_check"]["max_abs_logit_diff"] <= 1e-5
    assert rec["adapter_check"]["same_greedy"] == 2 and rec["merged_check"]["same_greedy"] == 2
    # reloaded independently, the way a user would, it matches the project's own loading
    policy = load_policy(cfg.model)
    load_trained(policy, run_dir)
    policy.model.eval()
    base = AutoModelForCausalLM.from_pretrained(cfg.model.name).eval()
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(cfg.model.name),
                                      str(adapter)).eval()
    merged = AutoModelForCausalLM.from_pretrained(str(tmp_path / "out" / "merged")).eval()
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.no_grad():
        ours = policy.model(ids).logits
        assert torch.allclose(ours, model(ids).logits, atol=1e-6)
        assert torch.allclose(ours, merged(ids).logits, atol=1e-4)
        assert (ours - base(ids).logits).abs().max() > 1e-4      # and the adapter matters
    assert json.loads((tmp_path / "out" / "export.json").read_text())["adapter_sha256"]


def test_the_export_answers_the_same_with_transformers_and_peft_alone(tiny_qwen, tmp_path):
    """tools/check_export.py, which uses no code of this project, reproduces the
    trained policy's recorded answers from the export, and notices when one differs."""
    import sys
    from pathlib import Path

    from grpo.export import export_run
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import check_export
    run_dir, _ = _trained_run(tiny_qwen, tmp_path)
    out = tmp_path / "out"
    rec = export_run(run_dir, out, merged=True, n_check=3, log=lambda *a: None)
    assert len(rec["questions"]) == 3 and all("answer" in q for q in rec["questions"])
    assert rec["greedy_settings"]["do_sample"] is False
    report = tmp_path / "check.json"
    assert check_export.main([str(out), "--json", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["adapter_same"] == 3 and result["merged_same"] == 3
    rec["questions"][1]["answer"] += " (not what the policy said)"
    (out / "export.json").write_text(json.dumps(rec))
    assert check_export.main([str(out), "--json", str(report)]) == 1
    result = json.loads(report.read_text())
    assert result["adapter_same"] == 2 and result["merged_same"] == 2


def test_export_refuses_what_it_cannot_export(tiny_qwen, tmp_path):
    from grpo.export import export_run
    with pytest.raises(ValueError, match="no finished run"):
        export_run(tmp_path, log=lambda *a: None)
    run_dir, cfg = _trained_run(tiny_qwen, tmp_path)
    train = json.loads((run_dir / "train.json").read_text())
    train["config"]["model"]["load_in_4bit"] = True
    (run_dir / "train.json").write_text(json.dumps(train))
    with pytest.raises(ValueError, match="4-bit"):
        export_run(run_dir, merged=True, log=lambda *a: None)


def test_export_check_catches_an_export_that_does_not_reproduce_the_policy(tiny_qwen, tmp_path,
                                                                            monkeypatch):
    """Reloaded onto a base model that is not the one trained on (here: the embeddings
    shifted), the export no longer reproduces the policy, and the check says so."""
    import torch

    import grpo.model as model_mod
    from grpo.export import export_run
    run_dir, _ = _trained_run(tiny_qwen, tmp_path)
    real, loads = model_mod.load_base_model, []

    def wrong_base(model_cfg):          # the first load builds the policy; later ones reload
        m = real(model_cfg)
        loads.append(m)
        if len(loads) > 1:
            with torch.no_grad():
                next(m.parameters()).add_(0.5)
        return m

    monkeypatch.setattr(model_mod, "load_base_model", wrong_base)
    with pytest.raises(RuntimeError, match="does not reproduce"):
        export_run(run_dir, tmp_path / "out", n_check=1, log=lambda *a: None)
    assert len(loads) == 2
