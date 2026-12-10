"""grpo.notebook.StageRunner: the resumable stages behind the Colab notebook."""
import json
import subprocess
import sys

import pytest

from grpo.notebook import (
    CodeChanged,
    Stage,
    StageFailed,
    StageRunner,
    _terminate,
    resources,
)


def _runner(tmp_path, code="c1", **kw):
    printed = []
    r = StageRunner(tmp_path / "out", code_version=code, retry_wait_s=0, print_fn=printed.append,
                    **kw)
    return r, printed


def _py(code):
    return [sys.executable, "-c", code]


def _counter_cmd(path, then=""):
    """A command that counts its own runs in ``path``, then runs ``then``."""
    return _py(f"import pathlib; p = pathlib.Path({str(path)!r}); "
               f"n = int(p.read_text()) + 1 if p.exists() else 1; p.write_text(str(n)); {then}")


def test_a_finished_stage_is_skipped_in_a_later_session(tmp_path):
    count = tmp_path / "count"
    stage = Stage("hello", "Say hello", command=_counter_cmd(count, "print('hello world')"))
    r, printed = _runner(tmp_path)
    r.run(stage)
    assert count.read_text() == "1" and "hello world" in printed
    assert "hello world" in (tmp_path / "out" / "logs" / "hello.log").read_text()
    r2, printed2 = _runner(tmp_path)                     # a new session after a disconnect
    r2.run(stage)
    assert count.read_text() == "1" and any("skipped" in p for p in printed2)
    assert len(r2.state["sessions"]) == 2


def test_a_stage_running_when_the_session_died_runs_again(tmp_path):
    count = tmp_path / "count"
    stage = Stage("work", "Work", command=_counter_cmd(count))
    r, _ = _runner(tmp_path)
    r.state["stages"]["work"] = dict(status="running", attempts=1, seconds=60.0)
    r._save()
    r2, printed = _runner(tmp_path)
    r2.run(stage)
    assert count.read_text() == "1" and any("[resume]" in p for p in printed)
    assert r2.record("work")["attempts"] == 2 and r2.record("work")["seconds"] >= 60.0


def test_failure_stops_with_the_log_tail_and_a_rerun_continues(tmp_path):
    r, _ = _runner(tmp_path)
    bad = Stage("s", "Stage", command=_py("print('step 1 ok'); import sys; sys.exit(3)"))
    with pytest.raises(StageFailed, match="exit code 3") as e:
        r.run(bad)
    assert "step 1 ok" in str(e.value) and r.record("s")["status"] == "failed"
    assert r.record("s")["attempts"] == 1                   # not transient: no retry
    r.run(Stage("s", "Stage", command=_py("print('fixed')")))
    assert r.record("s")["status"] == "done"


def test_transient_errors_are_retried(tmp_path):
    count = tmp_path / "count"
    flaky = _counter_cmd(count, "import sys; print('requests.exceptions.ConnectionError: x') "
                                "if n == 1 else None; sys.exit(1 if n == 1 else 0)")
    r, printed = _runner(tmp_path)
    r.run(Stage("dl", "Download", command=flaky, retries=2))
    assert count.read_text() == "2" and any("[retry]" in p for p in printed)
    assert r.record("dl")["attempts"] == 2


def test_out_of_memory_failures_carry_a_hint(tmp_path):
    r, _ = _runner(tmp_path)
    oom = _py("import sys; print('torch.OutOfMemoryError: CUDA out of memory.'); sys.exit(1)")
    with pytest.raises(StageFailed, match="GPU out of memory"):
        r.run(Stage("t", "Train", command=oom))


def test_missing_or_invalid_outputs_fail_the_stage(tmp_path):
    r, _ = _runner(tmp_path)
    with pytest.raises(StageFailed, match="missing output: a.json"):
        r.run(Stage("a", "A", command=_py("pass"), outputs=["a.json"]))
    out = tmp_path / "out"
    make = _py(f"open({str(out / 'a.json')!r}, 'w').write('{{\"acc\": 0.1}}')")

    def check(d):
        acc = json.loads((d / "a.json").read_text())["acc"]
        return ([] if acc > 0.5 else [f"acc {acc} too low"]), dict(acc=acc)
    with pytest.raises(StageFailed, match="acc 0.1 too low"):
        r.run(Stage("a", "A", command=make, outputs=["a.json"], validate=check))
    (out / "a.json").write_text('{"acc": 0.9}')
    assert r.run(Stage("a", "A", command=_py("pass"), outputs=["a.json"],
                       validate=check)) == {"acc": 0.9}


def test_deleted_outputs_or_new_parameters_rerun_a_finished_stage(tmp_path):
    out, count = tmp_path / "out", tmp_path / "count"
    make = _counter_cmd(count, f"open({str(out / 'x.txt')!r}, 'w').write('x')")
    r, _ = _runner(tmp_path)
    r.run(Stage("x", "X", command=make, outputs=["x.txt"], stage_key=dict(n=1)))
    (out / "x.txt").unlink()
    r.run(Stage("x", "X", command=make, outputs=["x.txt"], stage_key=dict(n=1)))
    r.run(Stage("x", "X", command=make, outputs=["x.txt"], stage_key=dict(n=2)))
    r.run(Stage("x", "X", command=make, outputs=["x.txt"], stage_key=dict(n=2)))
    assert count.read_text() == "3"


def test_python_stages_store_their_result(tmp_path):
    r, _ = _runner(tmp_path)
    assert r.run(Stage("f", "F", func=lambda runner: dict(answer=42))) == {"answer": 42}
    r2, _ = _runner(tmp_path)
    assert r2.result("f") == {"answer": 42}
    with pytest.raises(StageFailed, match="ZeroDivisionError"):
        r2.run(Stage("g", "G", func=lambda runner: 1 / 0))


def test_an_interrupted_python_stage_is_marked_and_reraised(tmp_path):
    def stop(runner):
        raise KeyboardInterrupt
    r, _ = _runner(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        r.run(Stage("k", "K", func=stop))
    assert r.record("k")["status"] == "interrupted"


def test_a_run_started_with_other_code_is_not_continued(tmp_path):
    _runner(tmp_path, code="abc")
    with pytest.raises(CodeChanged, match="abc"):
        _runner(tmp_path, code="def")


def test_an_unreadable_state_file_is_kept_and_replaced(tmp_path):
    r, _ = _runner(tmp_path)
    r.state_path.write_text("{half a json")
    r2, printed = _runner(tmp_path)
    assert any("unreadable" in p for p in printed) and r2.state["stages"] == {}
    assert list((tmp_path / "out").glob("_state.unreadable.*.json"))


def test_a_silent_stage_prints_a_heartbeat(tmp_path):
    r, printed = _runner(tmp_path, heartbeat_s=0.3)
    r.run(Stage("q", "Quiet", command=_py("import time; time.sleep(1.2)")))
    assert any("still running" in p for p in printed)


def test_stage_environment_reaches_only_its_command(tmp_path):
    r, printed = _runner(tmp_path, env={"SHARED": "1"})
    show = _py("import os; print('vars', os.environ.get('SHARED'), os.environ.get('ONLY'))")
    r.run(Stage("a", "A", command=show, env={"ONLY": "x"}))
    r.run(Stage("b", "B", command=show))
    assert "vars 1 x" in printed and "vars 1 None" in printed


def test_terminate_stops_the_whole_process_group():
    proc = subprocess.Popen(_py("import time; time.sleep(60)"), start_new_session=True)
    _terminate(proc)
    assert proc.poll() is not None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="PR_SET_PDEATHSIG is Linux")
def test_a_stage_dies_with_the_kernel(tmp_path):
    """Killing the process that runs the stage (the notebook kernel) must not leave
    the stage running on its own."""
    import os
    import signal
    import time
    pid_file = tmp_path / "pid"
    stage_cmd = _py(f"import os, time; open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
                    f"time.sleep(60)")
    kernel = subprocess.Popen(_py(
        "from grpo.notebook import Stage, StageRunner; "
        f"StageRunner({str(tmp_path / 'out')!r}, code_version='c').run("
        f"Stage('s', 'S', command={stage_cmd!r}))"))
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.1)
    child = int(pid_file.read_text())
    kernel.send_signal(signal.SIGKILL)
    kernel.wait()
    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(child, signal.SIGKILL)
        pytest.fail("the stage outlived the kernel")


def test_status_table_and_resources(tmp_path):
    r, _ = _runner(tmp_path)
    stages = [Stage("a", "Alpha", func=lambda runner: {}), Stage("b", "Beta", func=lambda x: {})]
    r.run(stages[0])
    table = r.status(stages)
    assert "Alpha" in table and "done" in table and "pending" in table
    res = resources([tmp_path])
    assert res["disk_free_gb"][str(tmp_path)] > 0 and "gpu" in res


def test_stage_definitions_are_checked():
    with pytest.raises(ValueError):
        Stage("a", "A")
    with pytest.raises(ValueError):
        Stage("a b", "A", func=lambda r: {})
