"""The training loop: one GRPO step per scheduled question, with telemetry,
checkpointing and a fingerprinted cache.

Files written to the run directory:

    adapter.pt      trained LoRA tensors
    train.json      config fingerprint, history (one list per metric), summary
    metrics.jsonl   one record per step, streamed while training
    checkpoint.pt   while training: the state after the last saved step (deleted
                    when training finishes; checkpoint.prev.pt is the one before)

A finished run is reused only if its fingerprint matches the current training
settings AND its adapter file exists. Restoring metrics without weights once
left the model at base state while every label said "GRPO".

An interrupted run (a Colab disconnect) resumes from its last checkpoint: the
adapter, the optimizer moments, every RNG, the history and the counters are
restored, so the resumed run draws the same rollouts and makes the same updates
as an uninterrupted one (bit for bit on CPU; on a GPU sampling is not bitwise
deterministic anyway).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from .algorithm import StepResult, build_prompt_ids, grpo_batch_step
from .config import fingerprint_of
from .evaluation.heldout import evaluate
from .rewards import CompositeReward, build_reward, partial_mass
from .stats import pass_at_k, window_mean
from .tracking import MetricsWriter, get_logger
from .utils import atomic_write, load_json, rng_state, save_json_atomic, set_rng_state, set_seed

# Sections whose settings change what training produces.
TRAINING_SECTIONS = ("experiment.seed", "model", "task", "reward", "algorithm", "sampling",
                     "training", "evaluation.telemetry_lam", "evaluation.telemetry_kappa")


# Before the first update the adapter is pristine, so policy == reference and KL == 0.
FIRST_UPDATE_KL_TOL = 1e-4


def training_fingerprint(cfg) -> str:
    """The settings that change training's outputs. With the progress chart on
    (``evaluation.curve_every`` > 0), also everything that changes the chart, which is
    stored with the training result; with it off, the fingerprint is as before."""
    ev = cfg.evaluation
    extra = None
    if ev.curve_every:
        d = cfg.to_dict()["evaluation"]
        extra = dict(curve={k: d[k] for k in ("curve_every", "curve_n", "curve_k", "seed",
                                              "batch_size", "decoding")})
    return fingerprint_of(cfg, TRAINING_SECTIONS, extra=extra)


CHECKPOINTS = ("checkpoint.pt", "checkpoint.prev.pt")      # newest first


def _plain(obj):
    """Python floats, ints, strings, lists and dicts only (numpy scalars become
    floats), so the checkpoint loads with ``torch.load(weights_only=True)``."""
    return json.loads(json.dumps(obj, default=float))


def save_checkpoint(run_dir: Path, state: dict) -> None:
    """Write the newest checkpoint atomically and keep the previous one: if the
    newest is ever unreadable (a disconnect while Drive was still syncing it),
    the run resumes from the one before instead of from scratch."""
    newest, previous = (run_dir / name for name in CHECKPOINTS)
    atomic_write(newest.with_name("checkpoint.next.pt"), lambda p: torch.save(state, p))
    if newest.exists():
        newest.replace(previous)
    run_dir.joinpath("checkpoint.next.pt").replace(newest)


def load_checkpoint(run_dir: Path, fingerprint: str, log) -> Optional[dict]:
    """The newest readable checkpoint written under the same training settings."""
    for name in CHECKPOINTS:
        path = run_dir / name
        if not path.exists():
            continue
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:                      # truncated or corrupt: try the older one
            log(f"WARNING {name} is unreadable ({type(e).__name__}); trying an older one")
            continue
        if state.get("fingerprint") != fingerprint:
            log(f"{name} was written under other settings: ignored")
            continue
        return state
    return None


def remove_checkpoints(run_dir: Path) -> None:
    for name in (*CHECKPOINTS, "checkpoint.next.pt"):
        (run_dir / name).unlink(missing_ok=True)


def rollout_telemetry(task, res: StepResult, sample: dict, reward: CompositeReward, cfg) -> Dict:
    """Per-step measurements of the sampled group. Arm-independent: exact
    correctness is always the task's evaluation metric, and partial credit is
    always measured at the FIXED telemetry (lam, kappa), never at a run's own
    training settings, so runs with different rewards stay comparable."""
    exact = [task.is_correct(t, sample) for t in res.texts]
    n_correct = int(sum(exact))
    g = len(res.texts)
    return dict(
        exact_rate=float(np.mean(exact)),
        strict_rate=float(np.mean([task.is_correct_strict(t, sample) for t in res.texts])),
        all_wrong=float(n_correct == 0),       # no correct answer: no correctness signal
        trunc_rate=float(np.mean(res.truncated)) if res.truncated else 0.0,
        entropy=res.entropy,
        format_rate=float(np.mean([task.follows_format(t) for t in res.texts])),
        partial_mass=partial_mass(task, res.texts, sample, cfg.evaluation.telemetry_lam,
                                  cfg.evaluation.telemetry_kappa),
        reward_mean=float(np.mean(res.rewards)),
        reward_std=float(np.std(res.rewards)),
        n_distinct=len({round(r, 6) for r in res.rewards}),
        pass_at_1=pass_at_k(g, n_correct, 1),
        pass_at_g=pass_at_k(g, n_correct, g),
        mean_len=float(np.mean(res.completion_lengths)),
        comp_var=reward.component_variance(res.breakdown),
    )


def _mean_telemetry(tels: List[Dict]) -> Dict:
    """One step's telemetry over its questions: the mean of each measurement (entropy
    over the groups that were scored; component variances per component). One
    question's telemetry is returned as it is."""
    if len(tels) == 1:
        return tels[0]
    out: Dict = {}
    for key in tels[0]:
        if key == "comp_var":
            out[key] = {c: float(np.mean([t[key][c] for t in tels])) for c in tels[0][key]}
        else:
            vals = [t[key] for t in tels if t[key] is not None]
            out[key] = float(np.mean(vals)) if vals else None
    return out


def summarize_history(hist: Dict[str, list], window: int) -> Dict[str, float]:
    updated = [kl for kl, s, nf in zip(hist["kl"], hist["skipped"], hist["nonfinite"], strict=True)
               if not (s or nf)]
    return dict(
        steps=len(hist["skipped"]),
        degenerate_rate=float(np.mean(hist["skipped"])),
        nonfinite_steps=int(sum(hist["nonfinite"])),
        first_update_kl=float(updated[0]) if updated else None,
        exact_first=window_mean(hist["exact_rate"], True, window),
        exact_last=window_mean(hist["exact_rate"], False, window),
        strict_first=window_mean(hist["strict_rate"], True, window),
        strict_last=window_mean(hist["strict_rate"], False, window),
        format_first=window_mean(hist["format_rate"], True, window),
        format_last=window_mean(hist["format_rate"], False, window),
        kl_last=window_mean(hist["kl"], False, window),
        all_wrong_first=window_mean(hist["all_wrong"], True, window),
        all_wrong_last=window_mean(hist["all_wrong"], False, window),
        trunc_rate_mean=float(np.mean(hist["trunc_rate"])),
        entropy_first=window_mean(hist["entropy"], True, window),
        entropy_last=window_mean(hist["entropy"], False, window),
        clip_frac_mean=float(np.mean(hist["clip_frac"])),
        ratio_dev_max=float(np.max(hist["ratio_dev"])),
    )


def train(policy, task, cfg, run_dir, log=None) -> dict:
    """Train (or restore) the adapter for ``cfg`` in ``run_dir``. Returns train.json."""
    log = log or get_logger().info
    run_dir = Path(run_dir)
    adapter_path, result_path = run_dir / "adapter.pt", run_dir / "train.json"
    fp = training_fingerprint(cfg)

    if result_path.exists():
        cached = load_json(result_path)
        if cached.get("fingerprint") == fp and policy.load_adapter(str(adapter_path)):
            log(f"training cached: metrics loaded AND weights restored "
                f"(adapter magnitude {policy.adapter_magnitude():.4f})")
            return cached
        log("training cache stale or adapter missing: retraining "
            "(otherwise the model would silently stay at base state)")

    reward = build_reward(cfg.reward, task)
    a = cfg.algorithm
    log(f"train: reward={reward.describe()} G={a.group_size} adv={a.advantage} loss={a.loss} "
        f"eps={a.epsilon} beta={a.beta} mu={a.mu} lr={cfg.training.lr} "
        f"dropout={cfg.model.lora_dropout} seed={cfg.experiment.seed} "
        f"on_policy={cfg.sampling.on_policy}")
    if not cfg.sampling.on_policy:
        log("WARNING sampling is not on-policy (temperature != 1, a top-p/top-k/repetition "
            "filter, or inherited model defaults): the loss scores answers with "
            "probabilities they were not sampled from")
    policy.reset()
    set_seed(cfg.experiment.seed)
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=cfg.training.lr)
    w = cfg.training.window
    steps = cfg.training.steps
    every = cfg.training.checkpoint_every

    hist, samples = defaultdict(list), {}
    records: List[dict] = []
    curve: List[dict] = []
    curve_every = cfg.evaluation.curve_every
    n_updates, start, minutes_before = 0, 0, 0.0
    ckpt = load_checkpoint(run_dir, fp, log) if every else None
    if ckpt is not None:
        policy.restore(ckpt["adapter"])
        optimizer.load_state_dict(ckpt["optimizer"])
        reward.failures.update(ckpt["failures"])
        hist = defaultdict(list, {k: list(v) for k, v in ckpt["hist"].items()})
        samples, records = dict(ckpt["samples"]), list(ckpt["records"])
        curve = list(ckpt.get("curve", []))
        n_updates, start, minutes_before = ckpt["n_updates"], ckpt["step"], ckpt["minutes"]
        set_rng_state(ckpt["rng"])
        log(f"resumed from the checkpoint after step {start}/{steps} "
            f"({minutes_before:.1f} min of training already done)")
    elif every:
        remove_checkpoints(run_dir)
    metrics = MetricsWriter(run_dir / "metrics.jsonl", records)

    def curve_point(steps_done: int) -> None:
        """A held-out mini-test of the current policy. Its random numbers are isolated
        (the RNG state is restored afterwards), so training draws exactly what it would
        have drawn without it."""
        state, t = rng_state(), time.time()
        ev = evaluate(policy, task, cfg, n=cfg.evaluation.curve_n, k=cfg.evaluation.curve_k,
                      show=0, log=lambda *a: None)
        set_rng_state(state)
        point = dict(step=steps_done, greedy_strict=ev["acc_strict"],
                     sampled_strict=ev.get("pass@1_strict"), format=ev["format"],
                     mean_len=ev["mean_len"], n=ev["n"], k=ev["k"], seconds=time.time() - t)
        curve.append(point)
        sampled = "" if point["sampled_strict"] is None else \
            f"sampled strict {point['sampled_strict']:.1%} | "
        log(f"  held-out after step {steps_done}: {sampled}greedy strict "
            f"{point['greedy_strict']:.1%} ({point['n']} questions, {point['seconds']:.0f}s)")

    if curve_every and start == 0:
        curve_point(0)
    B = cfg.training.questions_per_step
    schedule = task.schedule(steps * B, cfg.training.schedule_seed)
    t0 = time.time()
    for step in range(steps):
        if step < start:
            continue
        qis = schedule[step * B:(step + 1) * B]
        batch = [task[qi] for qi in qis]
        prompts = [build_prompt_ids(policy, task.messages(s)) for s in batch]
        res = grpo_batch_step(policy, prompts, batch, reward, optimizer, cfg)
        tel = _mean_telemetry([rollout_telemetry(task, g, s, reward, cfg)
                               for g, s in zip(res.groups, batch, strict=True)])
        record = dict(step=step + 1, question=qis[0] if B == 1 else list(qis),
                      skipped=float(res.skipped),
                      nonfinite=float(res.nonfinite), loss=res.loss,
                      grad_norm=res.grad_norm, kl=res.kl, clip_frac=res.clip_frac,
                      ratio_dev=res.ratio_dev, **{k: v for k, v in tel.items() if k != "comp_var"},
                      **{f"var_{k}": v for k, v in tel["comp_var"].items()},
                      **({"informative": res.informative} if B > 1 else {}))
        metrics.write(record)
        records.append(record)
        for k, v in record.items():
            if k not in ("step", "question"):
                hist[k].append(v)
        if res.nonfinite:
            n_bad = int(sum(hist["nonfinite"]))
            log(f"WARNING step {step + 1}: non-finite loss or gradient, update skipped "
                f"({n_bad} so far)")
            if n_bad > cfg.training.max_nonfinite_steps:
                raise RuntimeError(f"training stopped: {n_bad} non-finite updates (limit "
                                   f"{cfg.training.max_nonfinite_steps}); see {metrics.path}")
        if not (res.skipped or res.nonfinite):
            n_updates += 1
            if n_updates == 1 and res.kl > FIRST_UPDATE_KL_TOL:
                # The adapter is untouched before the first update (LoRA B = 0), so policy
                # and reference are the same model and the KL must be zero up to float noise.
                log(f"WARNING first update: KL {res.kl:.2e} > {FIRST_UPDATE_KL_TOL:g}; the "
                    f"policy did not start at the reference model")
        if step in (0, steps // 2, steps - 1):
            samples[str(step)] = res.texts[0]
        if (step + 1) % w == 0:
            s = slice(-w, None)
            log(f"  step {step + 1:3d} | exact {np.mean(hist['exact_rate'][s]):.3f} | "
                f"strict {np.mean(hist['strict_rate'][s]):.3f} | "
                f"pass@G {np.mean(hist['pass_at_g'][s]):.3f} | "
                f"fmt {np.mean(hist['format_rate'][s]):.3f} | "
                f"all-wrong {np.mean(hist['all_wrong'][s]):.0%} | "
                f"trunc {np.mean(hist['trunc_rate'][s]):.0%} | "
                f"H {window_mean(hist['entropy'][s], False, w):.2f} | "
                f"skip {np.mean(hist['skipped'][s]):.0%} | "
                f"KL {np.mean(hist['kl'][s]):.4f} | clip {np.mean(hist['clip_frac'][s]):.4f} | "
                f"|rho-1| {np.max(hist['ratio_dev'][s]):.1e} | "
                f"{minutes_before + (time.time() - t0) / 60:.1f}m")
        if curve_every and ((step + 1) % curve_every == 0 or step + 1 == steps):
            curve_point(step + 1)
        if every and (step + 1) % every == 0 and step + 1 < steps:
            save_checkpoint(run_dir, dict(
                fingerprint=fp, step=step + 1,
                adapter={k: v.cpu() for k, v in policy.snapshot().items()},
                optimizer=optimizer.state_dict(), rng=rng_state(),
                hist=_plain(dict(hist)), samples=dict(samples), records=_plain(records),
                curve=_plain(curve),
                n_updates=n_updates, failures=dict(reward.failures),
                minutes=minutes_before + (time.time() - t0) / 60))
            log(f"  checkpoint saved after step {step + 1}/{steps}")

    minutes = minutes_before + (time.time() - t0) / 60
    atomic_write(adapter_path, policy.save_adapter)
    log(f"training done in {minutes:.1f} min | adapter saved "
        f"(magnitude {policy.adapter_magnitude():.4f})")
    if any(reward.failures.values()):
        log(f"WARNING reward-component failures: {reward.failures}")
    result = dict(fingerprint=fp, config=cfg.to_dict(), minutes=minutes, samples=samples,
                  failures=reward.failures, summary=summarize_history(hist, w),
                  history={k: list(v) for k, v in hist.items()})
    if curve_every:
        result["curve"] = curve
    save_json_atomic(result, result_path)          # written last: its presence means "finished"
    remove_checkpoints(run_dir)
    return result


def load_trained(policy, run_dir) -> Optional[dict]:
    """Restore a finished run's adapter into ``policy`` (None if there is none)."""
    run_dir = Path(run_dir)
    if not (run_dir / "train.json").exists():
        return None
    if not policy.load_adapter(str(run_dir / "adapter.pt")):
        return None
    return load_json(run_dir / "train.json")
