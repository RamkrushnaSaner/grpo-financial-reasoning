"""Experiment management: one directory per run, cached stages, and the end-to-end
pipeline.

    <output_dir>/<name>/
      config.yaml       the fully resolved config that produced this run
      manifest.json     fingerprints, versions, git commit, command, timestamps,
                        hardware, model commit and dtypes, stage times, peak memory
      run.log           human-readable log
      metrics.jsonl     one record per training step
      train.json        training history and summary
      adapter.pt        trained LoRA weights
      checkpoint.pt     while training: the state after the last saved step
                        (checkpoint.prev.pt: the one before); deleted at the end
      eval_after.json   held-out evaluation of the trained policy (with records)
      comparison.json   paired before/after statistics
      probes.json       base-vs-trained answers to the probe questions
      report.md         everything above in one page
      curves.png, before_after.png
    <output_dir>/_baselines/<fingerprint>.json
                        base-model evaluations, shared by every run whose
                        model, task and evaluation settings match

Every stage is reused only when the settings that can change its output are
unchanged (fingerprints), so re-running a config resumes instead of repeating.
"""
from __future__ import annotations

import datetime
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import yaml

from .algorithm import build_prompt_ids
from .config import Config, fingerprint_of, load_config
from .data import build_task
from .evaluation import (
    compare,
    evaluate,
    format_comparison,
    plot_before_after,
    plot_curve,
    plot_training,
    render_report,
    run_probes,
    summarize_probes,
)
from .model import load_policy
from .rewards import build_reward
from .stats import holm, mean_sd, window_mean
from .tracking import get_logger
from .training import train, training_fingerprint
from .utils import file_sha256, load_json, save_json, save_json_atomic, set_seed
from .validation import validate_math, validate_reference_policy

# Settings that change a held-out evaluation of the BASE model. Training's ``sampling``
# and ``experiment.seed`` are deliberately absent: evaluation has its own decoding and
# its own seed, so runs that differ only in how they train share one baseline.
# ``model.dtype`` is present because precision changes answers (float16 gave another
# greedy answer than float32 on 3 of 20 questions); at "auto" it is left out of the hash
# (config.OMITTED_AT), so baselines cached before the setting existed stay valid.
# ``evaluation.batch_size`` likewise: batching can flip a near-tie, and at 1 (one question
# per call, the original evaluation) it is left out.
EVAL_KEYS = ("model.loader", "model.name", "model.revision", "model.load_in_4bit",
             "model.dtype", "task", "evaluation.decoding", "evaluation.n", "evaluation.k",
             "evaluation.k_questions", "evaluation.seed", "evaluation.batch_size")


def eval_fingerprint(cfg: Config, extra: Optional[dict] = None) -> str:
    """The fingerprint of a held-out evaluation: ``EVAL_KEYS`` plus ``extra``, and the
    sampling scheme when pass@k samples are drawn in batches (several questions per
    call draw other random numbers than one question per call, whose label is kept)."""
    if cfg.evaluation.k and cfg.evaluation.batch_size > 1:
        extra = dict(extra or {}, sampling="batched")
    return fingerprint_of(cfg, EVAL_KEYS, extra=extra)
# Settings that change how the policy is constructed (a loaded policy can be reused across
# configs that agree on these). The seed is one: it draws the LoRA A initialisation when
# the model is loaded, so reusing a policy loaded under another seed would make a sweep
# run differ from the same config run alone.
MODEL_KEYS = ("model", "experiment.seed")


def run_dir_for(cfg: Config) -> Path:
    return Path(cfg.experiment.output_dir) / cfg.experiment.name


def cached_json(path: Path, fingerprint: str, compute: Callable[[], dict], log=print) -> dict:
    """Return the stored result if its fingerprint matches, else compute and store."""
    if path.exists():
        stored = load_json(path)
        if stored.get("_fingerprint") == fingerprint:
            log(f"cache hit: {path}")
            return stored
        log(f"cache stale (settings changed): recomputing {path}")
    result = compute()
    result["_fingerprint"] = fingerprint
    save_json_atomic(result, path)
    return result


def _git_state() -> Optional[Dict[str, object]]:
    root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                                text=True, timeout=5, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                    capture_output=True, text=True, timeout=5).stdout.strip())
        return dict(commit=commit, dirty=dirty)
    except Exception:
        return None


def _versions() -> Dict[str, Optional[str]]:
    from importlib.metadata import PackageNotFoundError, version
    out: Dict[str, Optional[str]] = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "numpy"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def _hardware() -> Dict[str, object]:
    """What the run ran on. Colab can hand out a different GPU from one session to
    the next, and speed, memory and float behaviour depend on it."""
    import torch
    out: Dict[str, object] = dict(device="cpu", cuda=torch.version.cuda)
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out.update(device=torch.cuda.get_device_name(0), gpu_count=torch.cuda.device_count(),
                   gpu_memory_gb=round(props.total_memory / 2**30, 2),
                   compute_capability=f"{props.major}.{props.minor}",
                   cudnn=torch.backends.cudnn.version())
    return out


def model_commit(name: str, revision: Optional[str] = None,
                 cache_dir: Optional[str] = None) -> Optional[str]:
    """The Hugging Face commit the weights of ``name`` were loaded from.

    Read from the local Hugging Face cache, where every download lives in
    ``snapshots/<commit>/``: ``config._commit_hash`` is no longer set by
    transformers 5 (the first T4 run recorded ``commit: null``). None for a local
    directory or when nothing is cached."""
    import os
    if not name or os.path.isdir(name):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(name, "config.json", cache_dir=cache_dir,
                                      revision=revision or "main")
    except Exception:
        return None
    if isinstance(path, str):
        commit = Path(path).parent.name
        if len(commit) == 40 and all(c in "0123456789abcdef" for c in commit):
            return commit
    return None


def weights_by_dtype(model) -> Dict[str, Dict[str, int]]:
    """Parameters per dtype, counted in elements (not tensors), frozen and trainable
    apart: 336 small fp32 LoRA tensors must not outvote 290 large frozen ones."""
    out: Dict[str, Dict[str, int]] = {"frozen": {}, "trainable": {}}
    for p in model.parameters():
        part = out["trainable" if p.requires_grad else "frozen"]
        key = str(p.dtype).replace("torch.", "")
        part[key] = part.get(key, 0) + p.numel()
    return out


def frozen_dtype(model) -> str:
    """The dtype holding most frozen parameters ("uint8" for 4-bit layers)."""
    frozen = weights_by_dtype(model)["frozen"] or weights_by_dtype(model)["trainable"]
    return max(frozen, key=frozen.get)


def _model_info(policy) -> Dict[str, object]:
    """The weights actually loaded: Hugging Face commit and parameter dtypes (4-bit
    layers show as uint8). An unpinned model name can resolve to new weights later."""
    from collections import Counter
    params = list(policy.model.parameters())
    config = getattr(policy.model, "config", None)
    out: Dict[str, object] = dict(
        commit=(model_commit(getattr(config, "name_or_path", None) or "",
                             getattr(policy, "revision", None))
                or getattr(config, "_commit_hash", None)),
        weights=weights_by_dtype(policy.model),
        param_dtypes=dict(Counter(str(p.dtype).replace("torch.", "") for p in params)),
        trainable_params=sum(p.numel() for p in params if p.requires_grad),
        total_params=sum(p.numel() for p in params))
    head = getattr(policy.model, "get_output_embeddings", lambda: None)()
    if head is not None and getattr(head, "weight", None) is not None:
        out["lm_head_dtype"] = str(head.weight.dtype).replace("torch.", "")
    return out


def _peak_memory_gb() -> Optional[float]:
    import torch
    if not torch.cuda.is_available():
        return None
    return round(torch.cuda.max_memory_allocated() / 2**30, 3)


def update_manifest(run_dir: Path, **fields) -> dict:
    path = Path(run_dir) / "manifest.json"
    manifest = load_json(path)
    manifest.update(fields)
    save_json(manifest, path)
    return manifest


def write_manifest(run_dir: Path, cfg: Config, config_path: Optional[str]) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    manifest = dict(
        name=cfg.experiment.name,
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        config_path=config_path, command=" ".join(sys.argv),
        fingerprints=dict(training=training_fingerprint(cfg),
                          evaluation=eval_fingerprint(cfg)),
        versions=_versions(), git=_git_state(), platform=platform.platform(),
        hardware=_hardware())
    save_json(manifest, run_dir / "manifest.json")
    return manifest


def run_pipeline(cfg: Config, *, config_path: Optional[str] = None, probes: Optional[bool] = None,
                 policy=None) -> dict:
    """validate -> BEFORE -> train -> reference check -> AFTER -> compare -> probe -> report."""
    run_dir = run_dir_for(cfg)
    say = get_logger(log_file=run_dir / "run.log").info
    write_manifest(run_dir, cfg, config_path)
    say(f"run '{cfg.experiment.name}' -> {run_dir}/")

    say("== 1/6 mathematical validation (CPU) ==")
    val = validate_math(cfg.algorithm.epsilon, verbose=False)
    say(f"   gradient-direction corr {val['grad_corr']:.4f}; "
        f"clip fractions {val['clip_fracs']}  PASS")

    set_seed(cfg.experiment.seed)
    _reset_peak_memory()
    policy = policy if policy is not None else load_policy(cfg.model)
    update_manifest(run_dir, model=_model_info(policy))
    if cfg.model.loader == "hf_lora" and cfg.model.revision is None:
        say("   model.revision is not pinned: manifest.json records the commit actually loaded")
    task = build_task(cfg.task)
    eval_fp = eval_fingerprint(cfg)
    seconds: Dict[str, float] = {}
    tick = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal tick
        now = time.perf_counter()
        seconds[stage] = round(now - tick, 1)
        tick = now

    say("== 2/6 BEFORE: base model ==")

    baseline_path = Path(cfg.experiment.output_dir) / "_baselines" / f"{eval_fp}.json"

    def measure_before():
        policy.reset()
        assert not policy.is_trained(), "the baseline must be measured on the pristine adapter"
        return evaluate(policy, task, cfg, log=say, fingerprint=eval_fp,
                        progress_path=baseline_path.with_suffix(".partial.json"))
    before = cached_json(baseline_path, eval_fp, measure_before, say)
    lap("before")

    say("== 3/6 GRPO training ==")
    train_result = train(policy, task, cfg, run_dir, say)
    lap("train")
    ref = validate_reference_policy(policy, build_prompt_ids(policy, task.messages(task[0])),
                                    verbose=False)
    say(f"   reference vs trained policy: mean |diff log p| {ref['mean_abs_diff']:.3e} PASS")

    say("== 4/6 AFTER: trained model ==")
    if not policy.is_trained():
        raise RuntimeError("adapter is untrained: AFTER would equal BEFORE")
    after_fp = eval_fingerprint(cfg, extra=dict(
        training=train_result["fingerprint"], adapter=file_sha256(run_dir / "adapter.pt")))
    after = cached_json(run_dir / "eval_after.json", after_fp,
                        lambda: evaluate(policy, task, cfg, log=say, fingerprint=after_fp,
                                         progress_path=run_dir / "eval_after.partial.json"),
                        say)
    lap("after")

    say("== 5/6 comparison ==")
    comp = compare(before, after)
    comparison_text = format_comparison(comp)
    save_json(comp, run_dir / "comparison.json")
    say("\n" + comparison_text)
    plot_training(train_result["history"], str(run_dir / "curves.png"), cfg.algorithm.group_size)
    if train_result.get("curve"):
        plot_curve(train_result["curve"], str(run_dir / "curve.png"))
    plot_before_after(before, after, str(run_dir / "before_after.png"),
                      f"Before vs after {cfg.training.steps} GRPO updates"
                      + (f" of {cfg.training.questions_per_step} questions"
                         if cfg.training.questions_per_step > 1 else "")
                      + f" (n={after['n']})")

    probes_text = None
    use_probes = cfg.evaluation.probes if probes is None else probes
    if use_probes and task.probes():
        say("== 6/6 question-level probe ==")
        rows = run_probes(policy, task, task.probes(), cfg, reward=build_reward(cfg.reward, task),
                          n_samples=cfg.evaluation.k, log=say)
        save_json(rows, run_dir / "probes.json")
        probes_text = summarize_probes(rows)
        say("\n" + probes_text)
        lap("probes")

    (run_dir / "report.md").write_text(render_report(
        name=cfg.experiment.name, config_path=config_path, fingerprint=train_result["fingerprint"],
        validation=val, reference=ref, train=train_result, comparison=comparison_text,
        probes=probes_text))
    update_manifest(run_dir, stage_seconds=seconds, peak_memory_gb=_peak_memory_gb())
    say(f"artifacts -> {run_dir}/ (report.md, comparison.json, metrics.jsonl, curves.png, ...)")
    return dict(run_dir=str(run_dir), before=before, after=after, comparison=comp,
                train=train_result, policy=policy)


def evaluate_model(cfg: Config, *, run_dir: Optional[Path] = None, out: Path,
                   fresh: bool = False, log=print) -> dict:
    """Held-out evaluation of the base model, or of the adapter trained in ``run_dir``,
    under ``cfg``'s model and evaluation settings, stored at ``out`` (``grpo evaluate``).

    Cached like the pipeline's evaluations: the fingerprint is the evaluation's settings
    plus the adapter file's hash, so re-running returns the stored result and any change
    re-evaluates. Resumable: progress goes to ``<out>.partial`` (``fresh`` discards it).
    Use it to re-score saved adapters under new evaluation settings without retraining.
    """
    adapter = Path(run_dir) / "adapter.pt" if run_dir is not None else None
    if adapter is not None and not adapter.exists():
        raise FileNotFoundError(f"no trained adapter at {adapter}")   # before loading the model
    sha = file_sha256(adapter) if adapter is not None else None
    fp = eval_fingerprint(cfg, extra=dict(adapter=sha))
    partial = out.with_name(out.name + ".partial")
    if fresh:
        partial.unlink(missing_ok=True)

    def compute() -> dict:
        set_seed(cfg.experiment.seed)
        policy = load_policy(cfg.model)
        if adapter is not None and not policy.load_adapter(str(adapter)):
            raise RuntimeError(f"{adapter} did not load into {cfg.model.name}")
        what = f"the adapter in {run_dir}" if adapter is not None else "the base model"
        log(f"evaluating {what}: {cfg.evaluation.n} questions, k={cfg.evaluation.k}, "
            f"batch size {cfg.evaluation.batch_size}")
        result = evaluate(policy, build_task(cfg.task), cfg, log=log, progress_path=partial,
                          fingerprint=fp)
        result.update(adapter=str(adapter) if adapter is not None else None,
                      adapter_sha256=sha, batch_size=cfg.evaluation.batch_size,
                      model=_model_info(policy), hardware=_hardware())
        return result
    return cached_json(out, fp, compute, log=log)


def format_evaluation(result: dict) -> str:
    """One line: strict (primary), lenient, format, length, pass@k if sampled, time."""
    parts = [f"strict {100 * result['acc_strict']:.1f}%",
             f"lenient {100 * result['acc_overall']:.1f}%",
             f"format {100 * result['format']:.1f}%",
             f"mean length {result['mean_len']:.0f} tokens"]
    k = result.get("k")
    if k and "pass@1" in result:
        parts.append(f"pass@1 {100 * result['pass@1']:.1f}% / pass@{k} "
                     f"{100 * result[f'pass@{k}']:.1f}% (first {result['n_sampled']})")
    parts.append(f"{result['n']} questions in {result['eval_sec'] / 60:.1f} min "
                 f"(batch size {result.get('batch_size', 1)})")
    return " | ".join(parts)


# ------------------------------------------------------------------ several runs
def _row(rows: List[dict], key: str) -> dict:
    return next((r for r in rows if r["key"] == key), {})


def _group_key(config: dict) -> str:
    """Runs that differ only in their seed and name are repeats of one config."""
    import json
    c = {k: dict(v) if isinstance(v, dict) else v for k, v in config.items()}
    c["experiment"] = {k: v for k, v in c.get("experiment", {}).items()
                       if k not in ("seed", "name")}
    return json.dumps(c, sort_keys=True, default=str)


def summarize_runs(run_dirs: Sequence[Path]) -> List[dict]:
    """One row per run: the primary metric before and after (sampled strict accuracy
    where samples were drawn, else greedy strict, else lenient for older runs), its
    paired p-value against the base model and the Holm adjustment across the runs in
    the table, greedy strict and lenient accuracy after, and training health. Rows
    carry ``group`` so repeats of one config under different seeds can be aggregated
    (``aggregate_seeds``)."""
    rows = []
    for d in map(Path, run_dirs):
        if not (d / "train.json").exists() or not (d / "comparison.json").exists():
            rows.append(dict(run=d.name, status="incomplete"))
            continue
        tr, comp = load_json(d / "train.json"), load_json(d / "comparison.json")
        sampled = _row(comp["rows"], "pass@1_strict")
        strict = _row(comp["rows"], "acc_strict")
        lenient = _row(comp["rows"], "acc_overall")
        sampled = sampled if sampled.get("p_value") is not None else {}
        primary = sampled or strict or lenient
        h = tr["history"]
        w = tr["config"]["training"]["window"]
        train_curve = h["strict_rate"] if "strict_rate" in h else h["exact_rate"]
        rows.append(dict(
            run=d.name, status="done", group=_group_key(tr["config"]),
            seed=tr["config"]["experiment"]["seed"],
            metric="sampled_strict" if sampled else "strict" if strict else "lenient",
            acc_before=primary.get("before"), acc_after=primary.get("after"),
            p_value=primary.get("p_value"), greedy_after=strict.get("after"),
            lenient_after=lenient.get("after"),
            format_after=_row(comp["rows"], "format").get("after"),
            degenerate=tr["summary"]["degenerate_rate"],
            distinct=float(sum(h["n_distinct"]) / len(h["n_distinct"])),
            train_gain=(window_mean(train_curve, False, w) - window_mean(train_curve, True, w)),
            kl_last=tr["summary"]["kl_last"]))
    done = [r for r in rows if r["status"] == "done"]
    for r, p in zip(done, holm([r["p_value"] for r in done]), strict=True):
        r["p_holm"] = p
    return rows


def aggregate_seeds(rows: List[dict]) -> List[dict]:
    """Repeats of one config under different seeds, as mean, sd and range of the
    primary accuracy after training and of its change from the base model. The
    spread across seeds is the noise floor: a difference between configs smaller
    than it is not evidence that one config is better."""
    groups: Dict[str, List[dict]] = {}
    for r in rows:
        if r["status"] == "done":
            groups.setdefault(r["group"], []).append(r)
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        name = members[0]["run"]
        stem = name.rsplit("_s", 1)[0] if name.rsplit("_s", 1)[-1].isdigit() else name
        out.append(dict(config=stem, seeds=[m["seed"] for m in members],
                        metric=members[0]["metric"],
                        after=mean_sd([m["acc_after"] for m in members]),
                        change=mean_sd([m["acc_after"] - m["acc_before"] for m in members]),
                        significant=sum(1 for m in members
                                        if m.get("p_holm") is not None and m["p_holm"] < 0.05)))
    return out


def _pct(x: Optional[float], width: int) -> str:
    return f"{'n/a':>{width}}" if x is None else f"{x:>{width}.1%}"


def _p(x: Optional[float], width: int) -> str:
    return f"{'n/a':>{width}}" if x is None else f"{x:>{width}.2g}"


def format_summary(rows: List[dict]) -> str:
    head = (f"{'run':<22}{'base':>7}{'after':>8}{'p':>8}{'p_holm':>8}{'greedy':>8}"
            f"{'lenient':>9}{'format':>8}{'degen':>7}{'distinct':>9}{'gain':>8}{'KL':>8}")
    lines = [head, "-" * len(head)]
    for r in rows:
        if r["status"] != "done":
            lines.append(f"{r['run']:<22}  ({r['status']})")
            continue
        lines.append(f"{r['run']:<22}{_pct(r['acc_before'], 7)}{_pct(r['acc_after'], 8)}"
                     f"{_p(r['p_value'], 8)}{_p(r.get('p_holm'), 8)}"
                     f"{_pct(r.get('greedy_after'), 8)}{_pct(r['lenient_after'], 9)}"
                     f"{_pct(r['format_after'], 8)}"
                     f"{r['degenerate']:>7.1%}{r['distinct']:>9.2f}{r['train_gain']:>+8.3f}"
                     f"{r['kl_last']:>8.4f}")
    metrics = {r["metric"] for r in rows if r["status"] == "done"}
    what = {frozenset({"sampled_strict"}): "sampled strict accuracy, the share of the policy's "
            "own samples that are correct and in the Answer: <number> format (p: paired "
            "z-test over questions vs the base model)",
            frozenset({"strict"}): "greedy strict accuracy (p: paired McNemar test vs the base "
            "model)"}.get(frozenset(metrics), "each run's primary metric: sampled strict where "
                          "samples were drawn, else greedy strict, else lenient (older runs)")
    lines += ["", f"base/after: held-out {what}; p_holm: p adjusted for the number of runs in "
                  "this table (Holm); greedy: greedy strict accuracy after; "
                  "lenient: accuracy with the parser fallback; degen: share of skipped steps; "
                  "distinct: distinct rewards per group; gain: sampled correctness during "
                  "training, last minus first window."]
    seeds = aggregate_seeds(rows)
    if seeds:
        lines += ["", f"{'config':<22}{'seeds':>6}{'after (mean +/- sd)':>22}"
                      f"{'change (mean +/- sd)':>24}{'range of change':>20}{'sig.':>6}"]
        for g in seeds:
            a, c = g["after"], g["change"]
            lines.append(f"{g['config']:<22}{len(g['seeds']):>6}"
                         f"{a['mean']:>11.1%} +/- {a['sd'] * 100:>4.1f} pp"
                         f"{c['mean'] * 100:>+15.1f} +/- {c['sd'] * 100:>4.1f} pp"
                         f"{c['min'] * 100:>+11.1f} .. {c['max'] * 100:+.1f}"
                         f"{g['significant']:>3}/{len(g['seeds'])}")
        lines += ["", "Repeats of one config under different seeds. The sd of the change is "
                      "the noise floor: a difference between configs smaller than it is not "
                      "evidence. sig.: seeds whose Holm-adjusted p < 0.05."]
    elif len([r for r in rows if r["status"] == "done"]) > 1:
        lines += ["One seed per config: differences between runs include seed noise. "
                  "`grpo sweep CONFIG --seeds 1 2 3` measures it."]
    return "\n".join(lines)


def seed_overrides(path: str, overrides, seed: int) -> List[str]:
    """Overrides that run ``path`` under ``seed`` in its own directory, <name>_s<seed>."""
    name = load_config(path, overrides).experiment.name
    return [*(overrides or []), f"experiment.seed={seed}", f"experiment.name={name}_s{seed}"]


def sweep(config_paths: Sequence[str], overrides=None, probes: Optional[bool] = None,
          seeds: Optional[Sequence[int]] = None) -> List[dict]:
    """Run several configs in sequence, reusing the loaded model while the model
    settings stay the same, then summarise them side by side. With ``seeds``, each
    config runs once per seed (run directories ``<name>_s<seed>``) and the summary
    adds the spread across seeds."""
    jobs = [(path, seed_overrides(str(path), overrides, s) if seeds else overrides)
            for path in config_paths for s in (seeds or [None])]
    policy, policy_fp, run_dirs = None, None, []
    for path, ov in jobs:
        cfg = load_config(path, ov)
        fp = fingerprint_of(cfg, MODEL_KEYS)
        if fp != policy_fp:
            policy = None
            _free_gpu()
            policy_fp = fp
        out = run_pipeline(cfg, config_path=str(path), probes=probes, policy=policy)
        policy = out["policy"]
        run_dirs.append(Path(out["run_dir"]))
    return summarize_runs(run_dirs)


def _reset_peak_memory() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _free_gpu() -> None:
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
