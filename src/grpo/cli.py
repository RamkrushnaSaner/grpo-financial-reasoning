"""Command line interface: ``grpo <command>`` (or ``python -m grpo <command>``).

    grpo validate                         CPU checks of the reward and the GRPO math (~5 s)
    grpo config  CONFIG [--set k=v ...]   print the fully resolved config
    grpo run     CONFIG [--set k=v ...]   the full pipeline for one config
    grpo sweep   CONFIG ... [--set ...] [--seeds 1 2 3]
                                          several configs (each once per seed), then a summary
    grpo summarize RUN_DIR ...            the summary table for finished runs
    grpo ask     CONFIG --question ...    one question through the base and trained policy
    grpo evaluate CONFIG [--run-dir DIR] [--out FILE]
                                          held-out evaluation of the base model or a trained adapter
    grpo errors  RUN_DIR ... [--out FILE] why answers are wrong: every wrong greedy answer, by cause
    grpo export  RUN_DIR [--merged]       the trained adapter in the standard peft format
    grpo diagnose CONFIG [--out FILE]     model commit, sampling gap, speed, decoding effect
    grpo precision CONFIG [--out FILE]    4-bit vs bf16 vs fp16 vs fp32: speed, memory, soundness
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import yaml


def _add_config(p: argparse.ArgumentParser) -> None:
    p.add_argument("config", help="YAML config file")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                   help="override a setting, e.g. --set algorithm.mu=4 (repeatable)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="grpo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="CPU checks of the reward and the GRPO mathematics")

    p = sub.add_parser("config", help="print the fully resolved config")
    _add_config(p)

    p = sub.add_parser("run", help="run the full pipeline for one config")
    _add_config(p)
    p.add_argument("--no-probes", action="store_true", help="skip the question-level probe")

    p = sub.add_parser("sweep", help="run several configs, then summarise them")
    p.add_argument("configs", nargs="+", help="YAML config files")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", dest="overrides",
                   help="override applied to every config (repeatable)")
    p.add_argument("--seeds", nargs="+", type=int, metavar="SEED",
                   help="run every config once per training seed, in <name>_s<seed>, and "
                        "report the spread across seeds (the noise floor)")
    p.add_argument("--no-probes", action="store_true")

    p = sub.add_parser("summarize", help="summary table of finished run directories")
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--json", metavar="FILE",
                   help="also write the rows and the spread across seeds as JSON")

    p = sub.add_parser("ask", help="one question through the base and the trained policy")
    _add_config(p)
    p.add_argument("--question", required=True)
    p.add_argument("--context", default="")
    p.add_argument("--answer", type=float, help="ground truth, if known")
    p.add_argument("--answer-type", default="dollar",
                   choices=["dollar", "percentage", "ratio", "integer"])
    p.add_argument("--samples", type=int, default=0, help="also sample N answers for pass@k")
    p.add_argument("--sampled", action="store_true", help="sampled instead of greedy decoding")
    p.add_argument("--run-dir", help="trained run to load (default: the config's run directory)")

    p = sub.add_parser("evaluate",
                       help="held-out evaluation of the base model or a trained adapter")
    _add_config(p)
    p.add_argument("--run-dir",
                   help="trained run whose adapter to evaluate (default: the base model)")
    p.add_argument("--out", help="JSON result (default: <output_dir>/evaluate_<name>.json, or "
                                 "<run-dir>/evaluate.json)")
    p.add_argument("--fresh", action="store_true",
                   help="discard the progress of an interrupted evaluation")

    p = sub.add_parser("errors", help="why answers are wrong: every wrong greedy answer of "
                                      "finished runs (and of the base model), by cause")
    p.add_argument("run_dirs", nargs="+", metavar="RUN_DIR")
    p.add_argument("--out", help="write the tables and every wrong answer here (JSON)")
    p.add_argument("--no-baseline", action="store_true",
                   help="leave out the base model's evaluation")

    p = sub.add_parser("export", help="write a trained run as a standard peft adapter "
                                      "(and optionally a merged model), then check it")
    p.add_argument("run_dir", help="a finished run directory (train.json, adapter.pt)")
    p.add_argument("--out", help="output directory (default: <run_dir>/export)")
    p.add_argument("--merged", action="store_true",
                   help="also write a standalone model with the adapter merged into the weights")
    p.add_argument("--no-verify", action="store_true",
                   help="skip reloading the export and comparing it with the trained policy")
    p.add_argument("--check", type=int, default=4, metavar="N",
                   help="held-out questions to compare on (default 4)")

    p = sub.add_parser("diagnose", help="measure the model and GPU before a long job")
    _add_config(p)
    p.add_argument("--out", help="JSON report (default: <output_dir>/diagnose_<name>.json)")
    p.add_argument("--questions", type=int, default=4,
                   help="training questions for the sampling gap (one group each)")
    p.add_argument("--eval-questions", type=int, default=30,
                   help="held-out questions for the evaluation-decoding check (0 skips it)")
    p.add_argument("--no-speed", action="store_true", help="skip the timing of GRPO steps")
    p.add_argument("--fresh", action="store_true",
                   help="discard the progress of an interrupted run and measure everything")

    from .precision import CHOICES, PRECISIONS
    p = sub.add_parser("precision", help="which weight precision to use on this GPU")
    _add_config(p)
    p.add_argument("--out", help="JSON report (default: <output_dir>/precision_<name>.json)")
    p.add_argument("--precisions", nargs="+", default=list(PRECISIONS), choices=CHOICES,
                   help="measured in this order; the first is the reference for the drift")
    p.add_argument("--questions", type=int, default=3,
                   help="training questions whose sampled answers every precision is scored on")
    p.add_argument("--eval-questions", type=int, default=20,
                   help="held-out questions answered greedily by every precision")
    p.add_argument("--fresh", action="store_true",
                   help="discard the progress of an interrupted run and measure everything")
    return ap


def cmd_precision(args) -> None:
    from .config import load_config
    from .precision import format_precision_report, precision_study
    from .utils import save_json_atomic

    cfg = load_config(args.config, args.overrides)
    out = Path(args.out) if args.out else \
        Path(cfg.experiment.output_dir) / f"precision_{cfg.experiment.name}.json"
    partial = out.with_name(out.name + ".partial")
    if args.fresh:
        partial.unlink(missing_ok=True)
    report = precision_study(cfg, precisions=args.precisions, questions=args.questions,
                             eval_questions=args.eval_questions, partial_path=partial)
    save_json_atomic(report, out)
    print(format_precision_report(report))
    print(f"\nwrote {out}")


def cmd_diagnose(args) -> None:
    from .config import load_config
    from .diagnostics import diagnose, format_report
    from .utils import save_json_atomic

    cfg = load_config(args.config, args.overrides)
    out = Path(args.out) if args.out else \
        Path(cfg.experiment.output_dir) / f"diagnose_{cfg.experiment.name}.json"
    partial = out.with_name(out.name + ".partial")
    if args.fresh:
        partial.unlink(missing_ok=True)
    report = diagnose(cfg, questions=args.questions, eval_questions=args.eval_questions,
                      speed=not args.no_speed, partial_path=partial)
    save_json_atomic(report, out)
    print(format_report(report))
    print(f"\nwrote {out}")


def cmd_validate() -> None:
    from .rewards import validate_reward
    from .validation import validate_math
    print("reward properties")
    validate_reward()
    print("   bounded / monotonic / symmetric / distinct / scale-free / edge-safe   PASS\n")
    print("GRPO mathematics (tiny CPU model)")
    out = validate_math(verbose=True)
    print(f"\nALL PASS (gradient-direction correlation {out['grad_corr']:.4f})")
    print("Test 7 (reference != trained policy) needs a trained adapter; `grpo run` performs it.")


def cmd_evaluate(args) -> None:
    from .config import load_config
    from .experiment import evaluate_model, format_evaluation

    cfg = load_config(args.config, args.overrides)
    run_dir = Path(args.run_dir) if args.run_dir else None
    out = Path(args.out) if args.out else (run_dir / "evaluate.json" if run_dir else
                                           Path(cfg.experiment.output_dir) /
                                           f"evaluate_{cfg.experiment.name}.json")
    try:
        result = evaluate_model(cfg, run_dir=run_dir, out=out, fresh=args.fresh)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from None
    print(format_evaluation(result))
    print(f"wrote {out}")


def cmd_ask(args) -> None:
    from .config import load_config
    from .data import build_task
    from .evaluation import ask_both, render_ab
    from .experiment import run_dir_for
    from .model import load_policy
    from .rewards import build_reward
    from .training import load_trained

    cfg = load_config(args.config, args.overrides)
    run_dir = Path(args.run_dir) if args.run_dir else run_dir_for(cfg)
    missing = SystemExit(f"no trained run in {run_dir}: run `grpo run {args.config}` first")
    if not (run_dir / "adapter.pt").exists():
        raise missing                                  # fail before loading the model
    policy = load_policy(cfg.model)
    if load_trained(policy, run_dir) is None:
        raise missing
    task = build_task(cfg.task)
    sample = dict(context=args.context, question=args.question, answer=args.answer,
                  answer_type=args.answer_type if args.answer is not None else None)
    out = ask_both(policy, task, sample, cfg, reward=build_reward(cfg.reward, task),
                   greedy=not args.sampled, n_samples=args.samples)
    print(render_ab(sample, out))


def cmd_errors(args) -> None:
    from .evaluation.errors import analyse, format_table
    from .utils import save_json_atomic
    try:
        result = analyse(args.run_dirs, baseline=not args.no_baseline)
    except ValueError as e:
        raise SystemExit(f"errors: {e}") from None
    print("\nwrong greedy answers by cause, all runs together:")
    print(format_table(result["pooled"]))
    if result["baseline"]:
        print("\nthe base model:")
        print(format_table(result["baseline"]["by_type"]))
    if args.out:
        save_json_atomic(result, args.out)
        print(f"\nevery wrong answer: {args.out}")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate":
        cmd_validate()
    elif args.command == "config":
        from .config import load_config
        print(yaml.safe_dump(load_config(args.config, args.overrides).to_dict(), sort_keys=False),
              end="")
    elif args.command == "run":
        from .config import load_config
        from .experiment import run_pipeline
        cfg = load_config(args.config, args.overrides)
        run_pipeline(cfg, config_path=args.config, probes=False if args.no_probes else None)
    elif args.command == "sweep":
        from .experiment import format_summary, sweep
        rows = sweep(args.configs, args.overrides, probes=False if args.no_probes else None,
                     seeds=args.seeds)
        print("\n" + format_summary(rows))
    elif args.command == "summarize":
        from .experiment import aggregate_seeds, format_summary, summarize_runs
        rows = summarize_runs([Path(d) for d in args.run_dirs])
        print(format_summary(rows))
        if args.json:
            from .utils import save_json_atomic
            save_json_atomic(dict(runs=[{k: v for k, v in r.items() if k != "group"}
                                        for r in rows], seeds=aggregate_seeds(rows)), args.json)
    elif args.command == "ask":
        cmd_ask(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "errors":
        cmd_errors(args)
    elif args.command == "export":
        from .export import export_run
        try:
            export_run(args.run_dir, args.out, merged=args.merged, verify=not args.no_verify,
                       n_check=args.check)
        except (ValueError, RuntimeError) as e:      # a clear refusal, not a traceback
            raise SystemExit(f"export failed: {e}") from None
    elif args.command == "diagnose":
        cmd_diagnose(args)
    elif args.command == "precision":
        cmd_precision(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
