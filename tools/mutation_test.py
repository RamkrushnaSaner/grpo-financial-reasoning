#!/usr/bin/env python
"""Reintroduce every historical bug into a temporary copy of the repository and
check that the test suite fails for each one (README, "Testing").

    python tools/mutation_test.py          # ~10 minutes on a laptop CPU

Exit code 0 only if every mutation is caught.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# tests/test_mutations.py checks that every original below still occurs in the code; in a
# mutated copy it fails by construction, so it is left out of these runs.
PYTEST_ARGS = ["-q", "-x", "-p", "no:cacheprovider",
               "--deselect", "tests/test_mutations.py::test_every_mutation_still_applies"]

# (description, file, original text, mutated text). Each original must occur exactly once.
MUTATIONS = [
    ("mask starts at plen", "src/grpo/algorithm/rollout.py",
     "m[i, plen - 1:L - 1] = 1.0", "m[i, plen:L - 1] = 1.0"),
    ("flipped gradient sign", "src/grpo/algorithm/losses.py",
     "loss = -per_resp.mean()", "loss = per_resp.mean()"),
    ("advantage not divided by std", "src/grpo/algorithm/advantages.py",
     "return (r - r.mean()) / (s + eps)", "return r - r.mean()"),
    ("naive KL instead of k3", "src/grpo/algorithm/losses.py",
     "return torch.exp(delta) - delta - 1.0", "return -delta"),
    ("reference silently equals policy", "src/grpo/algorithm/rollout.py",
     "state_ctx = nullcontext() if use_adapter else policy.use_base()", "state_ctx = nullcontext()"),
    ("[\\d.]+ number regex", "src/grpo/data/financial.py",
     'ANSWER_RE = re.compile(r"Answer:\\s*\\$?(-?\\d+(?:\\.\\d+)?)")',
     'ANSWER_RE = re.compile(r"Answer:\\s*\\$?([\\d.]+)")'),
    ("NaN reward guard removed", "src/grpo/rewards/components.py",
     "    if not (math.isfinite(p) and math.isfinite(g)):\n        return 0.0\n    if verify(p, sample):",
     "    if verify(p, sample):"),
    ("cache restores metrics but not weights", "src/grpo/training.py",
     'if cached.get("fingerprint") == fp and policy.load_adapter(str(adapter_path)):',
     'if cached.get("fingerprint") == fp:'),
    ("single-use context manager", "src/grpo/model.py",
     "    def use_base(self) -> _UseBase:\n        return _UseBase(self)",
     "    def use_base(self):\n        import contextlib\n\n        @contextlib.contextmanager\n"
     "        def gen():\n            saved = self.snapshot()\n            self.restore(self.initial_lora)\n"
     "            try:\n                yield self\n            finally:\n                self.restore(saved)\n"
     "        if not hasattr(self, '_cm'):\n            self._cm = gen()\n        return self._cm"),
    ("gated component re-enables the fallback", "src/grpo/rewards/components.py",
     "graded_score(task.parse(t, strict=True), s, task.verify, lam, kappa)",
     "graded_score(task.parse(t), s, task.verify, lam, kappa)"),
    ("probe leaves the model at base after an error", "src/grpo/evaluation/probes.py",
     "    finally:\n        policy.restore(trained)", "    except KeyError:\n        policy.restore(trained)"),
    ("ratio != 1 at mu=1", "src/grpo/algorithm/step.py",
     "            logp_old = logp_new.detach()\n            result.entropy",
     "            logp_old = (logp_new + 1e-3).detach()\n            result.entropy"),
    ("ratio != 1 at mu=1 in a batched update", "src/grpo/algorithm/step.py",
     "                logp_old = logp_new.detach()\n                g.entropy",
     "                logp_old = (logp_new + 1e-3).detach()\n                g.entropy"),
    ("ratio != 1 with dropout (the separate rollout pass)", "src/grpo/algorithm/step.py",
     "        logp_old = logp_old.detach()\n        result.entropy",
     "        logp_old = (logp_old + 1e-3).detach()\n        result.entropy"),
    ("the single pass is used with dropout", "src/grpo/algorithm/step.py",
     "    if any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules()):\n        return False\n",
     ""),
    ("telemetry measured at the training lambda", "src/grpo/training.py",
     "partial_mass=partial_mass(task, res.texts, sample, cfg.evaluation.telemetry_lam,",
     "partial_mass=partial_mass(task, res.texts, sample, "
     "cfg.reward.components[0].params.get('lam', 0.3),"),
    ("v2 growth labels from the exact rate again", "src/grpo/data/financial.py",
     "round((rn - ro) / ro * 100, 2)", "round(g * 100, 2)"),
    ("before/after compared unpaired", "src/grpo/evaluation/report.py",
     "    paired = bool(common)", "    paired = False"),
    ("training cache keyed by name only", "src/grpo/training.py",
     'if cached.get("fingerprint") == fp and policy.load_adapter(str(adapter_path)):',
     'if policy.load_adapter(str(adapter_path)):'),
    ("evaluation sampling not seeded", "src/grpo/evaluation/heldout.py",
     "    if k:\n        set_seed(cfg.evaluation.seed)", "    if False:\n        set_seed(cfg.evaluation.seed)"),
    ("rollouts inherit the model's sampling defaults", "src/grpo/algorithm/rollout.py",
     '    kw["repetition_penalty"] = decoding.repetition_penalty\n', ""),
    ("evaluation decodes with training's sampling", "src/grpo/evaluation/heldout.py",
     "tok, dec = policy.tokenizer, cfg.evaluation.decoding",
     "tok, dec = policy.tokenizer, cfg.sampling"),
    ("reference check runs in train mode", "src/grpo/validation.py",
     "    policy.model.eval()\n    try:\n        lp_pol", "    try:\n        lp_pol"),
    ("NaN/inf guard removed", "src/grpo/algorithm/step.py",
     "        if not torch.isfinite(loss):\n            return _nonfinite(result, optimizer)\n"
     "        loss.backward()\n        result.grad_norm = float(torch.nn.utils.clip_grad_norm_(\n"
     "            policy.trainable_parameters(), cfg.training.grad_clip))\n"
     "        if not torch.isfinite(torch.tensor(result.grad_norm)):\n"
     "            return _nonfinite(result, optimizer)\n",
     "        loss.backward()\n        result.grad_norm = float(torch.nn.utils.clip_grad_norm_(\n"
     "            policy.trainable_parameters(), cfg.training.grad_clip))\n"),
    ("held-out questions repeat training questions", "src/grpo/data/base.py",
     "        if not self.dedup_eval:\n            return held", "        return held"),
    ("lenient accuracy is the headline metric", "src/grpo/evaluation/report.py",
     '        or next((r for r in rows if r["key"] == "acc_strict"), None) \\\n',
     "        or None \\\n"),
    ("greedy accuracy stays the headline although samples exist",
     "src/grpo/evaluation/report.py",
     '    acc = next((r for r in rows if r["key"] == "pass@1_strict" and r["test"] != "none"), '
     'None) \\\n', "    acc = None \\\n"),
    ("summary ranks runs by greedy accuracy although samples exist", "src/grpo/experiment.py",
     "        primary = sampled or strict or lenient", "        primary = strict or lenient"),
    ("no correction for comparing many runs", "src/grpo/experiment.py",
     'zip(done, holm([r["p_value"] for r in done]), strict=True)',
     'zip(done, [r["p_value"] for r in done], strict=True)'),
    ("evaluation sampled with the training seed", "src/grpo/evaluation/heldout.py",
     "set_seed(cfg.evaluation.seed)", "set_seed(cfg.experiment.seed)"),
    ("sweep reuses a model loaded under another seed", "src/grpo/experiment.py",
     'MODEL_KEYS = ("model", "experiment.seed")', 'MODEL_KEYS = ("model",)'),
    ("sampling gap measured against the filtered scores", "src/grpo/diagnostics.py",
     "logp = torch.log_softmax(logits[live].float(), -1)",
     "logp = torch.log_softmax(scores[live].float(), -1)"),
    ("absolute answer tolerance by default", "src/grpo/data/financial.py",
     'tolerance_mode: str = "relative", rel_tolerance', 'tolerance_mode: str = "absolute", rel_tolerance'),
    ("relative tolerance ignores the answer's size", "src/grpo/data/financial.py",
     "max(rel * abs(g), floor)", "max(rel, floor)"),
    ("configs cannot choose the tolerance rule", "src/grpo/data/financial.py",
     "tolerance_mode=cfg.tolerance_mode, rel_tolerance=cfg.rel_tolerance,",
     "rel_tolerance=cfg.rel_tolerance,"),
    ("format bonus for the tag alone", "src/grpo/data/financial.py",
     "        if self.strict_format:\n            return follows_contract(text, self.legacy_parser)\n",
     ""),
    ("[\\d.]+ number regex in the new parser", "src/grpo/data/financial.py",
     '|\\d+(?:\\.\\d+)?"\n', '|[\\d.]+"\n'),
    ("thousands separator ends the number", "src/grpo/data/financial.py",
     '_NUM = r"\\d{1,3}(?:,\\d{3})+(?:\\.\\d+)?|', '_NUM = r"'),
    ("Unicode minus dropped", "src/grpo/data/financial.py",
     "    text = text.translate(_MINUS)\n", ""),
    ("resumed training draws other random numbers", "src/grpo/training.py",
     '        set_rng_state(ckpt["rng"])\n', ""),
    ("resumed training duplicates metrics", "src/grpo/training.py",
     'MetricsWriter(run_dir / "metrics.jsonl", records)', 'MetricsWriter(run_dir / "metrics.jsonl")'),
    ("resumed evaluation draws other random numbers", "src/grpo/evaluation/heldout.py",
     '            set_rng_state(saved["rng"])\n', ""),
    ("checkpoint cadence invalidates caches", "src/grpo/config.py",
     "    for key in RESUME_ONLY:\n", "    for key in ():\n"),
    ("notebook reruns finished stages", "src/grpo/notebook.py",
     'return (rec.get("status") == "done" and', 'return (False and'),
    ("notebook retries every failure", "src/grpo/notebook.py",
     "transient = bool(TRANSIENT.search(tail))", "transient = True"),
    ("stage outlives the notebook kernel", "src/grpo/notebook.py",
     "preexec_fn=_die_with_parent)", "preexec_fn=None)"),
    ("precision drift measured against itself", "src/grpo/precision.py",
     'd = (logp - torch.tensor(g["logp"], dtype=torch.float64)).abs()', "d = (logp - logp).abs()"),
    ("precision recommendation ignores NaN/inf", "src/grpo/precision.py",
     '    return ("skipped" not in row and row["logprob_nonfinite"] == 0\n',
     '    return ("skipped" not in row\n'),
    ("baseline label ignores the precision", "src/grpo/experiment.py",
     '"model.dtype", "task", "evaluation.decoding"', '"task", "evaluation.decoding"'),
    ("baseline label ignores the evaluation batch size", "src/grpo/experiment.py",
     '"evaluation.seed", "evaluation.batch_size")', '"evaluation.seed")'),
    ("the progress chart perturbs training's random numbers", "src/grpo/training.py",
     "        set_rng_state(state)\n        point = dict(", "        point = dict("),
    ("the progress chart is lost on resume", "src/grpo/training.py",
     '        curve = list(ckpt.get("curve", []))', "        curve = []"),
    ("the training cache ignores the progress-chart settings", "src/grpo/training.py",
     "    if ev.curve_every:\n        d = cfg.to_dict()", "    if False:\n        d = cfg.to_dict()"),
    ("batching allowed with a repetition penalty", "src/grpo/config.py",
     "_require(self.batch_size == 1 or (self.decoding.repetition_penalty == 1.0",
     "_require(True or (self.decoding.repetition_penalty == 1.0"),
    ("a batched update sums its questions' gradients", "src/grpo/algorithm/step.py",
     "(loss / len(work)).backward()", "loss.backward()"),
    ("questions without signal dilute a batched update", "src/grpo/algorithm/step.py",
     "(loss / len(work)).backward()", "(loss / len(prompts)).backward()"),
    ("batched rollouts keep the prompt padding", "src/grpo/algorithm/rollout.py",
     "rows = out[j * group_size:(j + 1) * group_size, width - plen:]",
     "rows = out[j * group_size:(j + 1) * group_size, :]"),
    ("batched rollouts grouped by draw, not by question", "src/grpo/algorithm/rollout.py",
     "    ids = ids.repeat_interleave(group_size, dim=0)\n    mask = mask.repeat_interleave("
     "group_size, dim=0)", "    ids = ids.repeat(group_size, 1)\n    mask = mask.repeat("
     "group_size, 1)"),
    ("step telemetry reports the first question only", "src/grpo/training.py",
     "    if len(tels) == 1:\n        return tels[0]", "    if True:\n        return tels[0]"),
    ("batched evaluation pads on the right", "src/grpo/algorithm/rollout.py",
     "        ids[i, width - p.shape[1]:] = p[0]\n        mask[i, width - p.shape[1]:] = 1",
     "        ids[i, :p.shape[1]] = p[0]\n        mask[i, :p.shape[1]] = 1"),
    ("batched answer runs on past its stop token", "src/grpo/evaluation/heldout.py",
     "    ends = true_lengths(out, width, policy.stop_token_ids())\n    return [(tok.decode",
     "    ends = [out.shape[1]] * len(prompts)\n    return [(tok.decode"),
    ("batched samples grouped by draw, not by question", "src/grpo/evaluation/heldout.py",
     "ids, mask = ids.repeat_interleave(k, dim=0), mask.repeat_interleave(k, dim=0)",
     "ids, mask = ids.repeat(k, 1), mask.repeat(k, 1)"),
    ("sampled strict accuracy counts lenient answers", "src/grpo/evaluation/heldout.py",
     "strict = [int(bool(task.is_correct_strict(t, sample))) for t in texts]",
     "strict = [int(bool(task.is_correct(t, sample))) for t in texts]"),
    ("batched sampling keeps the one-at-a-time label", "src/grpo/experiment.py",
     "    if cfg.evaluation.k and cfg.evaluation.batch_size > 1:\n        extra = dict(",
     "    if False:\n        extra = dict("),
    ("batched answers returned in another order", "src/grpo/evaluation/heldout.py",
     "            for i, end in enumerate(ends)]",
     "            for i, end in reversed(list(enumerate(ends)))]"),
    ("grpo evaluate scores the base model, not the adapter", "src/grpo/experiment.py",
     "        if adapter is not None and not policy.load_adapter(str(adapter)):",
     "        if False:"),
    ("grpo evaluate reuses a result made for another adapter", "src/grpo/experiment.py",
     "fp = eval_fingerprint(cfg, extra=dict(adapter=sha))",
     "fp = eval_fingerprint(cfg)"),
    ("model.dtype ignored by the loader", "src/grpo/model.py",
     '        kwargs["dtype"] = getattr(torch, model_cfg.dtype)\n', "        pass\n"),
    ("model commit read from the config only", "src/grpo/experiment.py",
     "    if not name or os.path.isdir(name):\n        return None\n",
     "    return None\n"),
    ("dtypes counted by tensor", "src/grpo/experiment.py",
     "part[key] = part.get(key, 0) + p.numel()", "part[key] = part.get(key, 0) + 1"),
    ("stop detection uses only the tokenizer EOS", "src/grpo/algorithm/step.py",
     "    lengths = true_lengths(seqs, plen, stop_ids)\n    texts = [",
     "    lengths = true_lengths(seqs, plen, policy.tokenizer.eos_token_id)\n    texts = ["),
    ("batched stop detection uses only the tokenizer EOS", "src/grpo/algorithm/step.py",
     "        lengths = true_lengths(seqs, plen, stop_ids)\n        texts = [",
     "        lengths = true_lengths(seqs, plen, policy.tokenizer.eos_token_id)\n        texts = ["),
    ("a three-seed comparison uses the normal distribution", "src/grpo/stats.py",
     "p_value=min(1.0, 2.0 * t_sf(abs(t), df))", "p_value=math.erfc(abs(t) / math.sqrt(2))"),
    ("Welch's test uses the pooled degrees of freedom", "src/grpo/stats.py",
     "    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))",
     "    df = float(a.size + b.size - 2)"),
    ("the run-time estimate ignores the questions per update", "src/grpo/diagnostics.py",
     "cfg.training.steps * cfg.training.questions_per_step * per_question / 60",
     "cfg.training.steps * per_question / 60"),
    ("mean-centred advantages still divided by the spread", "src/grpo/algorithm/advantages.py",
     "    return r - r.mean()\n", "    return (r - r.mean()) / r.std()\n"),
    ("constant normalisation divides by the answers' lengths", "src/grpo/algorithm/losses.py",
     "loss = -per_token.sum() / (mask.shape[0] * max_tokens)",
     "loss = -per_token.sum() / mask.sum().clamp(min=1)"),
    ("token normalisation averages per answer", "src/grpo/algorithm/losses.py",
     "        loss = -per_token.sum() / mask.sum().clamp(min=1)\n",
     "        loss = -(per_token.sum(1) / mask.sum(1).clamp(min=1)).mean()\n"),
    ("the k2 KL term drops its importance weight", "src/grpo/algorithm/losses.py",
     "    w = torch.exp(logp_new - logp_old).detach()", "    w = torch.ones_like(logp_new)"),
    ("kl_estimator k2 silently keeps k3's gradient", "src/grpo/algorithm/losses.py",
     "kl_term = kl if kl_estimator == \"k3\" else k2_kl_loss(logp_ref, logp_new, logp_old)",
     "kl_term = kl"),
    ("the step drops the KL estimator setting", "src/grpo/algorithm/step.py",
     "        out[\"kl_estimator\"] = algo.kl_estimator", "        pass"),
    ("the matched beta averages over groups without a signal too", "src/grpo/algorithm/advantages.py",
     "        groups += int(k)", "        groups += b"),
    ("the matched beta uses the population sd, not group_std's", "src/grpo/algorithm/advantages.py",
     "    spread = total / groups * math.sqrt(group_size / (group_size - 1))",
     "    spread = total / groups"),
    ("the rounding check counts answers the tolerance accepts", "src/grpo/evaluation/rounding.py",
     "        if task.verify(pred, sample):\n            continue", "        if False:\n            continue"),
    ("the rounding check allows a whole unit instead of half", "src/grpo/evaluation/rounding.py",
     "abs(pred - truth) <= unit / 2 + 1e-9", "abs(pred - truth) <= unit + 1e-9"),
    ("the export checks the policy against itself", "src/grpo/export.py",
     "        check = _compare(policy.model, reloaded, questions, greedy_kw, policy.tokenizer)",
     "        check = _compare(policy.model, policy.model, questions, greedy_kw, policy.tokenizer)"),
    ("the export writes the untrained adapter", "src/grpo/export.py",
     "    adapter_dir = out / \"adapter\"\n", "    policy.reset()\n    adapter_dir = out / \"adapter\"\n"),
    ("the transformers-only check compares the recorded answers with themselves",
     "tools/check_export.py",
     'result["adapter_same"] = sum(a == b for a, b in zip(got, expected, strict=True))',
     'result["adapter_same"] = sum(a == b for a, b in zip(expected, expected, strict=True))'),
    ("a percent conversion counts as an arithmetic slip", "src/grpo/evaluation/errors.py",
     "            if any(_close(got, want * f, SLIP) for f in (1, 100, 0.01)):",
     "            if any(_close(got, want * f, SLIP) for f in (1,)):"),
    ("the error analysis counts leniently right answers as right",
     "src/grpo/evaluation/errors.py",
     '        if r["correct_strict"]:\n            continue',
     '        if r.get("correct", r["correct_strict"]):\n            continue'),
    ("a slip must be off by 1%, not by the answer tolerance", "src/grpo/evaluation/errors.py",
     "SLIP = 0.005 ", "SLIP = 0.01  "),
    ("the calculator check reads no setup written as a fraction", "src/grpo/evaluation/errors.py",
     '    factors = (1, 100) if sample.get("answer_type") == "percentage" else (1,)',
     '    factors = (1,)'),
    ("the same-training check ignores the trained adapter", "tools/same_training.py",
     "    out[\"adapter\"] = (ta.keys() == tb.keys()\n                      and all(torch.equal(ta[k], tb[k]) for k in ta))",
     "    out[\"adapter\"] = ta.keys() == tb.keys()"),
]


def main() -> int:
    missed = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, rel, old, new in MUTATIONS:
            work = Path(tmp) / "repo"
            if work.exists():
                shutil.rmtree(work)
            shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(
                "results", "__pycache__", ".pytest_cache", ".git", "*.egg-info"))
            f = work / rel
            src = f.read_text()
            if src.count(old) != 1:
                print(f"STALE   {name}: the original text no longer occurs exactly once in {rel}")
                missed.append(name)
                continue
            f.write_text(src.replace(old, new))
            env = {**os.environ, "PYTHONPATH": str(work / "src")}
            r = subprocess.run([sys.executable, "-m", "pytest", *PYTEST_ARGS],
                               cwd=work, capture_output=True, text=True, env=env)
            first = next((ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")), "")
            caught = r.returncode != 0
            print(f"{'CAUGHT ' if caught else 'MISSED!'} {name:<46} {first[:90]}", flush=True)
            if not caught:
                missed.append(name)
    print(f"\n{len(MUTATIONS) - len(missed)} of {len(MUTATIONS)} mutations caught")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
