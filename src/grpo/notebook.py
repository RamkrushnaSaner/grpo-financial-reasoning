"""Resumable stages for long notebook runs (Colab), standard library only.

A notebook that runs for hours on a Colab GPU will be disconnected sooner or
later. ``StageRunner`` makes "Runtime -> Run all" after a reconnect continue
where the last session stopped:

- Each stage is a command run in its own process (so a crash cannot take the
  kernel down, and GPU memory is fully released between stages) or a Python
  function. Its status, duration, attempts and validated result are saved in
  ``<out_dir>/_state.json`` after every change, atomically.
- A stage marked done whose outputs still exist is skipped. A stage that was
  running when the runtime died is simply run again: the ``grpo`` commands
  resume inside themselves (training checkpoints, evaluation progress,
  per-section diagnostics), so only the minutes since the last save are lost.
- Output is streamed to the cell and appended to ``<out_dir>/logs/<stage>.log``;
  a heartbeat line is printed when a stage is silent for a while.
- Failures that look transient (network, Hugging Face Hub) are retried with a
  pause; others stop the run with the log tail and a hint (out of memory, disk
  full).
- The state records the code version (git commit) the run started with; a
  later session with different code refuses to continue the same run, because
  finished stages would then mix two versions of the code.

Importing this module does not import torch, so the notebook kernel itself
never touches the GPU.
"""
from __future__ import annotations

import datetime
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

PathLike = Union[str, Path]
# A validator returns (problems, result): problems that make the stage fail, and a small
# JSON-serialisable result stored in the state (e.g. the measured numbers to show later).
Validator = Callable[[Path], Tuple[List[str], Dict[str, Any]]]

TRANSIENT = re.compile(
    r"ConnectionError|ConnectTimeout|ReadTimeout|Temporary failure in name resolution|"
    r"Connection reset by peer|RemoteDisconnected|HTTP Error 5\d\d|"
    r"\b(?:500|502|503|504) Server Error|huggingface_hub\.errors\.HfHubHTTPError|"
    r"LocalEntryNotFoundError|Read timed out", re.IGNORECASE)
HINTS = [
    (re.compile(r"CUDA out of memory|OutOfMemoryError", re.IGNORECASE),
     "GPU out of memory: restart the runtime (Runtime -> Restart session) and run all again; "
     "if it repeats, lower sampling.max_new_tokens or the group sizes in the parameters."),
    (re.compile(r"No space left on device|Errno 28", re.IGNORECASE),
     "Disk full: free space in Google Drive (or the runtime's disk) and run all again."),
    (re.compile(r"Transport endpoint is not connected|Input/output error", re.IGNORECASE),
     "Google Drive was unmounted: run the setup cell again (it remounts Drive), then run all."),
    (re.compile(r"CUDA error|device-side assert|NVIDIA driver", re.IGNORECASE),
     "CUDA error: restart the runtime and run all again; finished work is kept."),
]


class StageFailed(RuntimeError):
    """A stage failed for good; the message carries the log tail and a hint."""


class CodeChanged(RuntimeError):
    """The run directory was started with other code."""


@dataclass
class Stage:
    """One unit of resumable work.

    ``command`` (argv, run in a subprocess) or ``func`` (called with the runner,
    returns a JSON-serialisable dict). ``outputs`` are paths relative to the
    runner's ``out_dir`` that must exist when the stage is done; ``validate``
    checks them. ``retries`` extra attempts are made only for transient errors.
    ``stage_key`` changes force a rerun (e.g. the parameters the stage used).
    ``env`` adds environment variables for this stage's command only.
    """
    name: str
    title: str
    command: Optional[Sequence[str]] = None
    func: Optional[Callable[["StageRunner"], Dict[str, Any]]] = None
    outputs: Sequence[str] = ()
    validate: Optional[Validator] = None
    retries: int = 2
    stage_key: Mapping[str, Any] = field(default_factory=dict)
    expected_minutes: Optional[float] = None
    env: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (self.command is None) == (self.func is None):
            raise ValueError(f"stage {self.name}: give exactly one of command or func")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.name):
            raise ValueError(f"stage name {self.name!r}: letters, digits, _ . - only")


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def write_json_atomic(obj: Any, path: PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def resources(paths: Sequence[PathLike] = ()) -> Dict[str, Any]:
    """GPU (via nvidia-smi, so the kernel never initialises CUDA), RAM and free
    disk for each path."""
    out: Dict[str, Any] = {}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           timeout=15, check=True).stdout.strip().splitlines()[0]
        name, used, total = (x.strip() for x in q.split(","))
        out["gpu"] = dict(name=name, memory_used_mb=int(used), memory_total_mb=int(total))
    except Exception:
        out["gpu"] = None
    try:
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        out["ram_available_gb"] = round(int(info["MemAvailable"].split()[0]) / 2**20, 1)
    except Exception:
        out["ram_available_gb"] = None
    out["disk_free_gb"] = {}
    for p in paths:
        try:
            out["disk_free_gb"][str(p)] = round(shutil.disk_usage(p).free / 2**30, 1)
        except OSError:
            out["disk_free_gb"][str(p)] = None
    return out


class StageRunner:
    """Runs stages in order, persisting progress in ``<out_dir>/_state.json``."""

    def __init__(self, out_dir: PathLike, *, code_version: str, cwd: Optional[PathLike] = None,
                 env: Optional[Mapping[str, str]] = None, heartbeat_s: float = 120.0,
                 retry_wait_s: float = 30.0, min_free_gb: float = 1.0,
                 print_fn: Callable[[str], None] = print):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.logs = self.out_dir / "logs"
        self.logs.mkdir(exist_ok=True)
        self.state_path = self.out_dir / "_state.json"
        self.cwd = Path(cwd) if cwd else None
        self.env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
        self.heartbeat_s, self.retry_wait_s = heartbeat_s, retry_wait_s
        self.min_free_gb = min_free_gb
        self.print = print_fn
        self.state = self._load_state()
        recorded = self.state.get("code_version")
        if recorded and recorded != code_version:
            raise CodeChanged(
                f"{self.out_dir} was started with code {recorded}, this session has "
                f"{code_version}. Check out {recorded} to continue this run, or use a new "
                f"output folder for a fresh one.")
        self.state.setdefault("code_version", code_version)
        self.state.setdefault("created", _now())
        self.state.setdefault("stages", {})
        self.state.setdefault("sessions", []).append(_now())
        self._save()

    # ---------------------------------------------------------------- state
    def _load_state(self) -> Dict[str, Any]:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            backup = self.state_path.with_name(f"_state.unreadable.{int(time.time())}.json")
            shutil.copy(self.state_path, backup)
            self.print(f"WARNING {self.state_path} was unreadable (kept as {backup.name}); "
                       f"every stage will be checked again")
            return {}

    def _save(self) -> None:
        write_json_atomic(self.state, self.state_path)

    def record(self, name: str) -> Dict[str, Any]:
        return self.state["stages"].get(name, {})

    def result(self, name: str) -> Dict[str, Any]:
        return self.record(name).get("result", {})

    def is_done(self, stage: Stage) -> bool:
        rec = self.record(stage.name)
        return (rec.get("status") == "done" and rec.get("stage_key") == _plain(stage.stage_key)
                and all((self.out_dir / o).exists() for o in stage.outputs))

    def reset(self, name: str) -> None:
        """Forget a stage so the next run repeats it (its own caches still apply)."""
        self.state["stages"].pop(name, None)
        self._save()

    # ---------------------------------------------------------------- running
    def run(self, stage: Stage) -> Dict[str, Any]:
        """Run ``stage`` unless it is already done; return its validated result."""
        rec = self.record(stage.name)
        if self.is_done(stage):
            self.print(f"[done]  {stage.title}: finished {rec.get('finished')} "
                       f"in {rec.get('seconds', 0) / 60:.1f} min; skipped")
            return rec.get("result", {})
        if rec.get("status") == "running":
            self.print(f"[resume] {stage.title}: the last session stopped during this stage; "
                       f"continuing (work saved inside it is reused)")
        self._check_disk()
        expected = f", about {stage.expected_minutes:g} min" if stage.expected_minutes else ""
        self.print(f"[start] {stage.title}{expected}")
        rec = dict(status="running", started=_now(), stage_key=_plain(stage.stage_key),
                   attempts=rec.get("attempts", 0), seconds=rec.get("seconds", 0.0))
        self.state["stages"][stage.name] = rec
        self._save()
        log_path = self.logs / f"{stage.name}.log"
        t0 = time.time()
        attempt, func_result = 0, {}
        while True:
            attempt += 1
            rec["attempts"] += 1
            self._save()
            try:
                if stage.command is not None:
                    code, tail = self._run_command(stage, log_path)
                else:
                    code, tail, func_result = self._run_func(stage, log_path)
            except KeyboardInterrupt:
                rec.update(status="interrupted", seconds=rec["seconds"] + time.time() - t0)
                self._save()
                self.print(f"[stop]  {stage.title}: interrupted; run the cell again to continue")
                raise
            if code == 0:
                break
            transient = bool(TRANSIENT.search(tail))
            if transient and attempt <= stage.retries:
                wait = self.retry_wait_s * attempt
                self.print(f"[retry] {stage.title}: transient error (attempt {attempt}); "
                           f"retrying in {wait:.0f} s")
                time.sleep(wait)
                continue
            rec.update(status="failed", finished=_now(), seconds=rec["seconds"] + time.time() - t0,
                       error=tail[-2000:])
            self._save()
            hint = next((h for pattern, h in HINTS if pattern.search(tail)), None)
            raise StageFailed(
                f"{stage.title} failed (exit code {code}; full log: {log_path}).\n"
                f"--- last lines ---\n{tail[-2500:]}\n"
                + (f"--- hint ---\n{hint}" if hint else
                   "Fix the cause and run the cell again; finished stages are kept."))
        missing = [o for o in stage.outputs if not (self.out_dir / o).exists()]
        problems, result = ([f"missing output: {m}" for m in missing], {}) if missing else \
            (stage.validate(self.out_dir) if stage.validate else ([], {}))
        if stage.func is not None and not missing:
            result = {**func_result, **result}
        rec.update(seconds=rec["seconds"] + time.time() - t0, finished=_now(),
                   result=_plain(result))
        if problems:
            rec.update(status="failed", error="; ".join(problems))
            self._save()
            raise StageFailed(f"{stage.title}: the outputs did not pass validation:\n- "
                              + "\n- ".join(problems))
        rec["status"] = "done"
        self._save()
        self.print(f"[done]  {stage.title} in {rec['seconds'] / 60:.1f} min")
        return result

    def _check_disk(self) -> None:
        free = resources([self.out_dir])["disk_free_gb"].get(str(self.out_dir))
        if free is not None and free < self.min_free_gb:
            raise StageFailed(f"only {free} GB free at {self.out_dir}; free some space first")

    def _run_command(self, stage: Stage, log_path: Path) -> Tuple[int, str]:
        cmd = [str(c) for c in stage.command]
        lines: "queue.Queue[Optional[str]]" = queue.Queue()
        tail: List[str] = []
        with open(log_path, "a") as log:
            log.write(f"\n===== {_now()} attempt: {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=self.cwd, env={**self.env, **stage.env},
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1,
                                    errors="replace", start_new_session=True,
                                    preexec_fn=_die_with_parent)

            def pump() -> None:
                assert proc.stdout is not None
                for line in proc.stdout:
                    lines.put(line)
                lines.put(None)
            threading.Thread(target=pump, daemon=True).start()
            t0 = last = time.time()
            try:
                while True:
                    try:
                        line = lines.get(timeout=min(self.heartbeat_s, 30.0))
                    except queue.Empty:
                        if time.time() - last >= self.heartbeat_s:
                            self.print(f"        ... still running ({(time.time() - t0) / 60:.1f} "
                                       f"min)")
                            last = time.time()
                        continue
                    if line is None:
                        break
                    last = time.time()
                    text = line.rstrip("\n")
                    self.print(text)
                    log.write(line)
                    log.flush()
                    tail.append(text)
                    del tail[:-60]
                code = proc.wait()
            except KeyboardInterrupt:
                _terminate(proc)
                log.write(f"===== {_now()} interrupted\n")
                raise
            log.write(f"===== {_now()} exit code {code}\n")
        return code, "\n".join(tail)

    def _run_func(self, stage: Stage, log_path: Path) -> Tuple[int, str, Dict[str, Any]]:
        import traceback
        with open(log_path, "a") as log:
            log.write(f"\n===== {_now()} attempt: {stage.name}()\n")
            try:
                result = stage.func(self) or {}
                log.write(json.dumps(_plain(result), default=str)[:5000] + "\n")
                return 0, "", result
            except KeyboardInterrupt:
                raise
            except Exception:
                tb = traceback.format_exc()
                log.write(tb)
                return 1, tb, {}

    # ---------------------------------------------------------------- reporting
    def status(self, stages: Sequence[Stage]) -> str:
        rows = [f"{'#':>2}  {'stage':<38}{'status':<13}{'minutes':>8}  note"]
        for i, s in enumerate(stages, 1):
            rec = self.record(s.name)
            status = "done" if self.is_done(s) else rec.get("status", "pending")
            if status == "done" and not self.is_done(s):
                status = "outdated"
            minutes = f"{rec.get('seconds', 0) / 60:.1f}" if rec.get("seconds") else ""
            note = (rec.get("error", "") or "").splitlines()[-1:] if status == "failed" else []
            rows.append(f"{i:>2}  {s.title[:37]:<38}{status:<13}{minutes:>8}  "
                        f"{(note[0] if note else '')[:60]}")
        return "\n".join(rows)


def _die_with_parent() -> None:
    """In the stage's process (Linux): receive SIGTERM when the notebook kernel dies
    (Runtime -> Restart session, a crash), so no orphaned stage keeps running on the
    GPU and later races a resumed one for the same checkpoint files."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG
    except Exception:
        pass


def _terminate(proc: subprocess.Popen) -> None:
    """Stop a stage's whole process group (the command and anything it started)."""
    import signal
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def _plain(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


def python_command(*args: str) -> List[str]:
    """argv running a module with the kernel's own interpreter."""
    return [sys.executable, *args]
