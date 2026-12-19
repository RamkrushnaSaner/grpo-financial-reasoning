"""tools/same_training.py: the check that decides whether results trained with an
earlier commit can serve as the reference for a new comparison."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import same_training  # noqa: E402

# the published objective, so that a change to the k3 KL term changes the update
FAST = ["--set", "training.steps=2", "--set", "training.questions_per_step=2",
        "--set", "algorithm.advantage=group_std", "--set", "algorithm.loss_normalisation=answer",
        "--set", "algorithm.kl_estimator=k3", "--set", "algorithm.beta=0.04"]


def _copy_src(tmp_path):
    dst = tmp_path / "src"
    shutil.copytree(ROOT / "src", dst, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    return dst


def test_the_same_code_trains_identically(tmp_path):
    out = tmp_path / "r.json"
    assert same_training.main(["--ref-src", str(_copy_src(tmp_path)), *FAST,
                               "--json", str(out)]) == 0
    assert '"identical": true' in out.read_text()


def test_a_change_to_the_update_is_detected(tmp_path):
    src = _copy_src(tmp_path)
    losses = src / "grpo" / "algorithm" / "losses.py"
    text = losses.read_text()
    assert text.count("return torch.exp(delta) - delta - 1.0") == 1
    losses.write_text(text.replace("return torch.exp(delta) - delta - 1.0",
                                   "return 2 * (torch.exp(delta) - delta - 1.0)"))
    out = tmp_path / "r.json"
    assert same_training.main(["--ref-src", str(src), *FAST, "--json", str(out)]) == 1
    result = json.loads(out.read_text())
    assert result["checks"]["adapter"] is False and result["max_adapter_diff"] > 0


def test_real_mode_reports_minutes_and_the_repeat(tmp_path, capsys):
    """--real keeps the config's model (here the CPU stand-in, set explicitly) and
    --repeat trains the earlier code twice; on the CPU both agree exactly."""
    out = tmp_path / "r.json"
    assert same_training.main(["--ref-src", str(_copy_src(tmp_path)), "--real", "--repeat",
                               *FAST, "--set", "model.loader=tiny",
                               "--set", "model.load_in_4bit=false", "--json", str(out)]) == 0
    result = json.loads(out.read_text())
    assert "model.loader=tiny" not in result["settings"][:2]     # not forced by the tool
    assert result["real"] and result["identical"] and result["max_adapter_diff"] == 0.0
    assert set(result["minutes"]) == {"reference", "current", "reference_again"}
    assert set(result["devices"].values()) == {"cpu"}
    assert all(result["repeat_checks"].values()) and result["repeat_max_adapter_diff"] == 0.0
    text = capsys.readouterr().out
    assert "trained twice: identical" in text and "training minutes" in text


def test_settings_the_earlier_code_cannot_read_are_reported(tmp_path, capsys):
    src = _copy_src(tmp_path)
    config = src / "grpo" / "config.py"
    text = config.read_text()          # an "earlier" code without the KL setting
    old = '    kl_estimator: str = "k3"'
    assert text.count(old) == 1
    config.write_text(text.replace(old, ""))
    assert same_training.main(["--ref-src", str(src), *FAST,
                               "--set", "algorithm.kl_estimator=k2"]) == 2
    assert "could not compare" in capsys.readouterr().out


@pytest.mark.skipif(subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                   capture_output=True).returncode != 0,
                    reason="not a git checkout")
def test_a_commit_is_checked_out_and_cleaned_up():
    before = subprocess.run(["git", "worktree", "list"], cwd=ROOT, capture_output=True,
                            text=True).stdout
    assert same_training.main(["HEAD", *FAST]) in (0, 1)   # 1 if the tree has local edits
    after = subprocess.run(["git", "worktree", "list"], cwd=ROOT, capture_output=True,
                           text=True).stdout
    assert after == before
