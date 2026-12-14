"""grpo.precision: the recommendation rule and the command on the CPU model."""
import json

import pytest

from grpo.cli import main
from grpo.config import load_config
from grpo.precision import MAX_DRIFT, precision_config, recommend


def _row(group, update, drift, bad=0):
    return dict(sec_per_full_group=group, sec_per_update=update, logprob_drift_mean=drift,
                logprob_nonfinite=bad, update_nonfinite=0)


def test_recommendation_is_the_fastest_sound_precision():
    rows = {"float32": _row(10, 3, 0.0), "bfloat16": _row(6, 2, 0.01),
            "float16": _row(4, 1, 0.001, bad=3),                     # overflowed
            "4bit": _row(5, 2, MAX_DRIFT * 3),                         # far from float32
            "4bit:float16": dict(skipped="4-bit weights need a GPU")}
    rec = recommend(dict(precisions=rows))
    assert rec["precision"] == "bfloat16" and rec["seconds_per_full_step"] == 8
    assert recommend(dict(precisions={"float16": _row(1, 1, 0.0, bad=1)}))["precision"] is None


def test_precision_names_map_to_model_settings():
    cfg = load_config("configs/base.yaml")
    assert precision_config(cfg, "4bit").model.load_in_4bit
    assert precision_config(cfg, "4bit").model.dtype == "auto"
    c = precision_config(cfg, "4bit:float16").model
    assert c.load_in_4bit and c.dtype == "float16"
    c = precision_config(cfg, "bfloat16").model
    assert not c.load_in_4bit and c.dtype == "bfloat16"
    with pytest.raises(ValueError):
        precision_config(cfg, "int8")


def test_precision_command_on_the_cpu_model(tmp_path, capsys):
    out = tmp_path / "p.json"
    main(["precision", "configs/cpu_smoke.yaml", "--out", str(out), "--precisions", "float32",
          "4bit", "--questions", "1", "--eval-questions", "2",
          "--set", f"experiment.output_dir={tmp_path}"])
    r = json.loads(out.read_text())
    assert r["order"] == ["float32", "4bit"] and r["recommended"]["precision"] == "float32"
    assert "skipped" in r["precisions"]["4bit"]
    assert "Precision study" in capsys.readouterr().out
