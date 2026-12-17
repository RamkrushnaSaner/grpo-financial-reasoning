"""``grpo diagnose`` on the tiny CPU model: every measurement runs, the adapter
is left untouched, and the report is JSON. The sampling gap needs a Hugging Face
model and is tested in test_hf_integration.py."""
import json

import pytest
import yaml

from grpo.cli import main
from grpo.config import load_config
from grpo.diagnostics import diagnose, estimate_minutes, format_report

SMOKE = "configs/cpu_smoke.yaml"


def test_diagnose_runs_every_measurement_on_the_cpu_model(tmp_path):
    cfg = load_config(SMOKE, [f"experiment.output_dir={tmp_path}"])
    r = diagnose(cfg, questions=1, eval_questions=2, log=lambda *a: None)
    json.dumps(r)                                                   # serialisable
    assert r["environment"]["libraries"]["torch"]
    assert "skipped" in r["sampling_gap"]                           # no output_scores
    assert set(r["evaluation_decoding"]) >= {"config", "questions"}
    (rows,) = r["speed"].values()                                   # CPU: one precision
    sizes = [x["group_size"] for x in rows]          # 6, 12, the config's G and pass@k's k
    assert sizes == sorted({6, 12, cfg.algorithm.group_size, cfg.evaluation.k})
    assert all(x["sec_per_step"] > 0 and x["sec_per_rollout"] > 0 for x in rows)
    assert r["estimate_minutes"]["run_without_baseline"] > r["estimate_minutes"]["training"]
    text = format_report(r)
    assert "Model commit" in text and "G=12" in text and "Estimated minutes" in text
    assert not list(tmp_path.iterdir())                             # nothing cached


def test_estimate_uses_the_config_group_size_and_pass_at_k_cost():
    cfg = load_config("configs/base.yaml", {"evaluation.k": 6, "evaluation.k_questions": 60,
                                            "evaluation.batch_size": 1,
                                            "training.questions_per_step": 1})
    speed = [dict(group_size=6, sec_per_step=20.0, sec_per_rollout=12.0),
             dict(group_size=12, sec_per_step=35.0, sec_per_rollout=22.0)]
    est = estimate_minutes(cfg, speed, {"config": {"sec_per_question": 6.0}})
    assert est["training"] == pytest.approx(60 * 20.0 / 60)
    # B questions per update: B steps' worth of questions (an upper bound, see the docstring)
    batched = estimate_minutes(cfg.with_overrides({"training.questions_per_step": 8}), speed,
                               {"config": {"sec_per_question": 6.0}})
    assert batched["training"] == pytest.approx(8 * est["training"])
    # 200 greedy questions at 6 s, plus pass@6 on the first 60 at one group's sampling
    assert est["one_evaluation"] == pytest.approx((200 * 6.0 + 60 * 12.0) / 60)
    assert est["run_without_baseline"] == pytest.approx(20 + 2 * est["one_evaluation"])


def test_diagnose_command_writes_the_report(tmp_path, capsys):
    out = tmp_path / "d" / "diag.json"
    main(["diagnose", SMOKE, "--out", str(out), "--questions", "1", "--eval-questions", "2",
          "--no-speed", "--set", f"experiment.output_dir={tmp_path}"])
    r = json.loads(out.read_text())
    assert r["config"] == "cpu_smoke" and "speed" not in r
    assert "Model commit" in capsys.readouterr().out
    assert yaml.safe_load(out.read_text())                          # plain JSON


def test_interrupted_diagnose_resumes_at_the_first_unfinished_section(tmp_path, monkeypatch):
    import grpo.diagnostics as d

    class Disconnect(Exception):
        pass

    def dying(*args, **kwargs):
        raise Disconnect
    cfg = load_config(SMOKE, [f"experiment.output_dir={tmp_path}"])
    partial = tmp_path / "diag.json.partial"
    monkeypatch.setattr(d, "step_speed", dying)
    with pytest.raises(Disconnect):
        diagnose(cfg, questions=1, eval_questions=2, log=lambda *a: None, partial_path=partial)
    monkeypatch.undo()
    assert {"model", "sampling_gap", "evaluation_decoding"} <= \
        set(json.loads(partial.read_text())["report"])
    monkeypatch.setattr(d, "evaluation_decoding_effect", dying)       # must not run again
    logs = []
    r = diagnose(cfg, questions=1, eval_questions=2, log=logs.append, partial_path=partial)
    assert any("resuming" in m for m in logs)
    assert r["speed"] and r["evaluation_decoding"]["questions"] == 2
    assert "speed_runs" not in r and not partial.exists()
    other = diagnose(cfg.with_overrides({"task.seed": 7}), questions=1, eval_questions=0,
                     speed=False, log=lambda *a: None, partial_path=partial)
    assert "evaluation_decoding" not in other and "speed" not in other
