"""The real CLI end to end with the tiny CPU model standing in for Qwen
(configs/cpu_smoke.yaml). Catches wiring bugs unit tests miss: argument
parsing, run directories, fingerprinted caching, report and plot writing."""
import json
from pathlib import Path

import pytest
import yaml

from grpo.cli import build_parser, main

ROOT = Path(__file__).resolve().parents[1]
SMOKE = str(ROOT / "configs" / "cpu_smoke.yaml")
ARTIFACTS = ("config.yaml", "manifest.json", "run.log", "metrics.jsonl", "train.json",
             "adapter.pt", "eval_after.json", "comparison.json", "probes.json", "report.md",
             "curves.png", "before_after.png")


def _run(tmp_path, *extra):
    out = tmp_path / "results"
    assert main(["run", SMOKE, "--set", f"experiment.output_dir={out}", *extra]) == 0
    return out


def test_validate(capsys):
    assert main(["validate"]) == 0
    assert "ALL PASS" in capsys.readouterr().out


def test_config_prints_the_resolved_config(capsys):
    main(["config", SMOKE, "--set", "algorithm.mu=2"])
    cfg = yaml.safe_load(capsys.readouterr().out)
    assert cfg["algorithm"]["mu"] == 2 and cfg["model"]["loader"] == "tiny"
    assert cfg["experiment"]["name"] == "cpu_smoke"


def test_run_writes_every_artifact(tmp_path):
    out = _run(tmp_path)
    run = out / "cpu_smoke"
    for f in ARTIFACTS:
        assert (run / f).exists(), f
    assert len(list((out / "_baselines").glob("*.json"))) == 1
    report = (run / "report.md").read_text()
    assert "gradient-direction correlation" in report and "PROBE SUMMARY" in report
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["fingerprints"]["training"] == json.loads(
        (run / "train.json").read_text())["fingerprint"]
    # provenance: what the run ran on, which weights, how long each stage took
    assert manifest["hardware"]["device"] and "cuda" in manifest["hardware"]
    assert manifest["model"]["param_dtypes"] and manifest["model"]["trainable_params"] > 0
    assert {"before", "train", "after", "probes"} <= set(manifest["stage_seconds"])
    assert "peak_memory_gb" in manifest
    after = json.loads((run / "eval_after.json").read_text())
    assert len(after["records"]) == after["n"]


def test_evaluate_scores_the_base_model_and_reuses_the_result(tmp_path, capsys):
    out = tmp_path / "base.json"
    args = ["evaluate", SMOKE, "--set", f"experiment.output_dir={tmp_path}", "--out", str(out)]
    assert main(args) == 0
    first = json.loads(out.read_text())
    assert first["adapter"] is None and len(first["records"]) == first["n"]
    assert "strict" in capsys.readouterr().out
    assert main(args) == 0                                       # same settings: stored result
    assert "cache hit" in capsys.readouterr().out
    assert json.loads(out.read_text()) == first
    assert main([*args, "--set", "evaluation.batch_size=4"]) == 0   # new settings: re-evaluated
    printed = capsys.readouterr().out
    assert "cache stale" in printed and "batch size 4" in printed
    assert json.loads(out.read_text())["records"] == first["records"]


def test_evaluate_rescores_a_trained_run_exactly(tmp_path):
    """Re-scoring a run's saved adapter under the run's own settings gives exactly the
    records of the evaluation the pipeline made right after training."""
    out = _run(tmp_path, "--no-probes")
    run_dir, ev = out / "cpu_smoke", tmp_path / "rescored.json"
    base = ["evaluate", SMOKE, "--set", f"experiment.output_dir={out}", "--out", str(ev)]
    assert main(base) == 0                  # the base model first, into the same file:
    assert main([*base, "--run-dir", str(run_dir)]) == 0    # the adapter is in the key
    result = json.loads(ev.read_text())
    assert result["adapter"] == str(run_dir / "adapter.pt")
    assert result["records"] == json.loads((run_dir / "eval_after.json").read_text())["records"]


def test_evaluate_without_an_adapter_stops_before_loading(tmp_path):
    with pytest.raises(SystemExit, match="no trained adapter"):
        main(["evaluate", SMOKE, "--run-dir", str(tmp_path / "missing"),
              "--out", str(tmp_path / "x.json")])


def test_run_with_the_progress_chart_plots_and_reports_it(tmp_path):
    out = _run(tmp_path, "--no-probes", "--set", "evaluation.curve_every=1",
               "--set", "evaluation.curve_n=2", "--set", "evaluation.curve_k=2")
    run = out / "cpu_smoke"
    curve = json.loads((run / "train.json").read_text())["curve"]
    steps = json.loads((run / "train.json").read_text())["config"]["training"]["steps"]
    assert [p["step"] for p in curve] == list(range(steps + 1))
    assert (run / "curve.png").stat().st_size > 0
    report = (run / "report.md").read_text()
    assert "## Progress during training" in report and "| 0 |" in report


def test_each_precision_measures_its_own_baseline(tmp_path):
    """Two runs that differ only in model.dtype must not share a base-model evaluation."""
    out = _run(tmp_path, "--no-probes")
    _run(tmp_path, "--no-probes", "--set", "model.dtype=float16")
    baselines = sorted((out / "_baselines").glob("*.json"))    # each written only when measured
    assert len(baselines) == 2, [b.name for b in baselines]


def test_rerun_resumes_from_caches_and_a_change_invalidates_them(tmp_path):
    out = _run(tmp_path)
    run = out / "cpu_smoke"
    mtimes = {f: (run / f).stat().st_mtime for f in ("adapter.pt", "eval_after.json")}
    baseline = next((out / "_baselines").glob("*.json"))
    base_mtime = baseline.stat().st_mtime
    _run(tmp_path, "--no-probes")                                  # nothing changed
    assert {f: (run / f).stat().st_mtime for f in mtimes} == mtimes
    assert baseline.stat().st_mtime == base_mtime
    assert "cache hit" in (run / "run.log").read_text()
    _run(tmp_path, "--no-probes", "--set", "training.steps=3")      # training changed
    assert (run / "adapter.pt").stat().st_mtime != mtimes["adapter.pt"]
    assert baseline.stat().st_mtime == base_mtime                 # baseline still valid
    assert len(json.loads((run / "train.json").read_text())["history"]["kl"]) == 3


def test_ask_after_run(tmp_path, capsys):
    out = _run(tmp_path, "--no-probes")
    capsys.readouterr()
    main(["ask", SMOKE, "--set", f"experiment.output_dir={out}", "--question", "What was revenue?",
          "--context", "Revenue was $5.0B.", "--answer", "5.0", "--samples", "2"])
    assert "TRAINED" in capsys.readouterr().out


def test_ask_without_a_trained_run_fails_clearly(tmp_path):
    with pytest.raises(SystemExit, match="no trained run"):
        main(["ask", SMOKE, "--set", f"experiment.output_dir={tmp_path}", "--question", "q"])


def test_sweep_and_summarize(tmp_path, capsys):
    out = tmp_path / "results"
    other = tmp_path / "binary.yaml"
    other.write_text(f"extends: {SMOKE}\nreward:\n  components:\n"
                     "    - {name: correct_binary}\n    - {name: format, weight: 0.1}\n")
    main(["sweep", SMOKE, str(other), "--set", f"experiment.output_dir={out}", "--no-probes"])
    text = capsys.readouterr().out
    assert "cpu_smoke" in text and "binary" in text
    main(["summarize", str(out / "cpu_smoke"), str(out / "binary"), str(out / "missing")])
    assert "(incomplete)" in capsys.readouterr().out


def test_sweep_with_seeds_reports_the_noise_floor(tmp_path, capsys):
    out = tmp_path / "results"
    main(["sweep", SMOKE, "--seeds", "1", "2", "--set", f"experiment.output_dir={out}",
          "--no-probes"])
    text = capsys.readouterr().out
    for s in (1, 2):
        cfg = yaml.safe_load((out / f"cpu_smoke_s{s}" / "config.yaml").read_text())
        assert cfg["experiment"]["seed"] == s and cfg["experiment"]["name"] == f"cpu_smoke_s{s}"
    assert len(list((out / "_baselines").glob("*.json"))) == 1   # one base-model evaluation
    assert "p_holm" in text and "noise floor" in text
    assert any(line.startswith("cpu_smoke ") and line.split()[1] == "2"
               for line in text.splitlines())


def _fake_run(d, *, seed, p, before=0.2, after=0.3, lr=1e-5):
    from grpo.utils import save_json
    d.mkdir(parents=True)
    rows = [dict(key="acc_strict", before=before, after=after, p_value=p),
            dict(key="acc_overall", before=before, after=after + 0.1, p_value=p),
            dict(key="format", before=0.9, after=0.9, p_value=1.0)]
    save_json(dict(rows=rows), d / "comparison.json")
    save_json(dict(config=dict(experiment=dict(seed=seed, name=d.name),
                               training=dict(window=1, lr=lr)),
                   summary=dict(degenerate_rate=0.1, kl_last=0.01),
                   history=dict(n_distinct=[3, 4], strict_rate=[0.2, 0.5])), d / "train.json")
    return d


def test_summary_uses_the_sampled_strict_accuracy_when_recorded(tmp_path):
    """Runs evaluated with samples are summarised by their sampled strict accuracy and its
    paired p-value; the greedy strict accuracy is a column next to it. Older runs
    without samples keep greedy strict accuracy."""
    from grpo.experiment import format_summary, summarize_runs
    from grpo.utils import load_json, save_json
    new = _fake_run(tmp_path / "new_s1", seed=1, p=0.2, before=0.56, after=0.6)
    comp = load_json(new / "comparison.json")
    comp["rows"].insert(0, dict(key="pass@1_strict", before=0.23, after=0.47, p_value=1e-30))
    save_json(comp, new / "comparison.json")
    old = _fake_run(tmp_path / "old_s1", seed=1, p=0.2, before=0.56, after=0.6, lr=1e-4)
    rows = summarize_runs([new, old])
    assert (rows[0]["metric"], rows[0]["acc_before"], rows[0]["acc_after"]) == \
        ("sampled_strict", 0.23, 0.47)
    assert rows[0]["p_value"] == 1e-30 and rows[0]["greedy_after"] == 0.6
    assert (rows[1]["metric"], rows[1]["acc_after"]) == ("strict", 0.6)
    text = format_summary(rows)
    assert "greedy" in text.splitlines()[0] and "sampled strict where samples" in text
    assert "own samples" in format_summary(rows[:1])


def test_summary_holm_adjusts_across_runs_and_groups_seeds(tmp_path):
    from grpo.experiment import aggregate_seeds, format_summary, summarize_runs
    runs = [_fake_run(tmp_path / "base_s1", seed=1, p=0.01, after=0.30),
            _fake_run(tmp_path / "base_s2", seed=2, p=0.04, after=0.26),
            _fake_run(tmp_path / "fast", seed=1, p=0.03, lr=1e-4)]
    rows = summarize_runs(runs)
    assert [r["p_holm"] for r in rows] == pytest.approx([0.03, 0.06, 0.06])
    assert rows[0]["metric"] == "strict" and rows[0]["train_gain"] == pytest.approx(0.3)
    (g,) = aggregate_seeds(rows)                       # "fast" differs in lr: its own group
    assert g["config"] == "base" and g["seeds"] == [1, 2] and g["significant"] == 1
    assert g["change"]["mean"] == pytest.approx(0.08) and g["change"]["sd"] > 0
    assert "noise floor" in format_summary(rows)
    assert "--seeds" in format_summary(summarize_runs(runs[1:]))   # one seed each: a hint
    out = tmp_path / "summary.json"
    main(["summarize", *map(str, runs), "--json", str(out)])
    saved = json.loads(out.read_text())
    assert [r["run"] for r in saved["runs"]] == ["base_s1", "base_s2", "fast"]
    assert saved["seeds"][0]["config"] == "base" and saved["seeds"][0]["seeds"] == [1, 2]


def test_parser_lists_the_documented_commands():
    sub = next(a for a in build_parser()._actions if a.dest == "command")
    assert set(sub.choices) == {"validate", "config", "run", "sweep", "summarize", "ask",
                                "evaluate", "errors", "export", "diagnose", "precision"}


def test_logger_switches_file_between_runs(tmp_path):
    """Regression: get_logger used to return early once ANY handler existed, so a
    second run in the same session never wrote its own log file."""
    from grpo.tracking import get_logger
    a, b = tmp_path / "a" / "run.log", tmp_path / "b" / "run.log"
    get_logger(log_file=a).info("first")
    get_logger(log_file=b).info("second")
    assert "first" in a.read_text() and "second" not in a.read_text()
    assert "second" in b.read_text()


def test_interrupted_run_resumes_and_matches_an_uninterrupted_one(tmp_path, monkeypatch, capsys):
    """`grpo run` killed during training (a Colab disconnect), then started again:
    the baseline is reused, training resumes from its checkpoint, and the final
    comparison is identical to a run that was never interrupted."""
    import grpo.training as training

    class Disconnect(Exception):
        pass
    real, calls = training.grpo_batch_step, {"n": 0}

    def dying(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 3:
            raise Disconnect
        return real(*args, **kwargs)
    common = ["--set", "training.checkpoint_every=2", "--no-probes"]
    main(["run", SMOKE, "--set", f"experiment.output_dir={tmp_path / 'ref'}", *common])
    out = tmp_path / "out"
    monkeypatch.setattr(training, "grpo_batch_step", dying)
    with pytest.raises(Disconnect):
        main(["run", SMOKE, "--set", f"experiment.output_dir={out}", *common])
    monkeypatch.undo()
    capsys.readouterr()
    main(["run", SMOKE, "--set", f"experiment.output_dir={out}", *common])
    log = capsys.readouterr().out
    assert "cache hit" in log and "resumed from the checkpoint after step 2/4" in log
    ref = json.loads((tmp_path / "ref" / "cpu_smoke" / "comparison.json").read_text())
    got = json.loads((out / "cpu_smoke" / "comparison.json").read_text())
    assert got == ref


# ---------------------------------------------------------------- model provenance
def _fake_hf_cache(root, repo="Org/model", commit="a" * 40, main=True):
    snap = root / f"models--{repo.replace('/', '--')}" / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    if main:
        refs = root / f"models--{repo.replace('/', '--')}" / "refs"
        refs.mkdir()
        (refs / "main").write_text(commit)
    return commit


def test_model_commit_is_read_from_the_hugging_face_cache(tmp_path):
    """transformers 5 no longer sets config._commit_hash, so Phase 0 recorded
    commit: null; the snapshot folder the weights came from names the commit."""
    pytest.importorskip("huggingface_hub")     # installed with transformers, not in the CPU job
    from grpo.experiment import model_commit
    commit = _fake_hf_cache(tmp_path)
    assert model_commit("Org/model", cache_dir=str(tmp_path)) == commit
    assert model_commit("Org/model", revision=commit, cache_dir=str(tmp_path)) == commit
    assert model_commit("Org/other", cache_dir=str(tmp_path)) is None
    assert model_commit(str(tmp_path), cache_dir=str(tmp_path)) is None      # a local folder


def test_dtypes_are_counted_by_size_not_by_tensor(tmp_path):
    """Phase 0 labelled bf16 weights "float32" because 336 small fp32 LoRA tensors
    outnumbered 290 large frozen ones."""
    import torch

    from grpo.experiment import frozen_dtype, weights_by_dtype
    big = torch.nn.Linear(256, 256).to(torch.bfloat16).requires_grad_(False)
    small = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(5))
    model = torch.nn.ModuleDict(dict(big=big, small=small))
    w = weights_by_dtype(model)
    assert w["frozen"] == {"bfloat16": 256 * 256 + 256} and w["trainable"] == {"float32": 30}
    assert frozen_dtype(model) == "bfloat16"


def test_export_reports_a_refusal_without_a_traceback(tmp_path):
    with pytest.raises(SystemExit, match="export failed: no finished run"):
        main(["export", str(tmp_path)])
