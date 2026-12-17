"""Does this code train exactly as an earlier version did?

Runs one small training-and-evaluation on the CPU stand-in model (no download,
seconds) with an earlier version of ``src/grpo`` and with this one, from the same
resolved settings, and compares the trained adapter tensors, the training history
and the evaluation records bit for bit. Use it before reusing results trained with
an earlier commit as the reference for a new comparison: a code change that is
meant to leave the default path alone must leave these identical.

    python tools/same_training.py REF [--config C] [--set key=value ...] [--json OUT]
    python tools/same_training.py --ref-src DIR ...     # an earlier src/ directory

REF is a git commit (checked out in a temporary worktree). Settings added after
REF are left out while they hold the value that reproduces the earlier behaviour
(``grpo.config.OMITTED_AT``), so the earlier code can read the settings file.

Exit status: 0 identical, 1 different, 2 could not compare. The check exercises the
code paths the CPU model runs (sampling, rewards, advantages, the loss, the update,
batched updates, evaluation); code that runs only on a GPU (4-bit loading,
CUDA-specific branches) is not covered, so the list of changed files is reported
next to the verdict.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def resolved_settings(config: str, sets: list) -> dict:
    from grpo.config import OMITTED_AT, load_config
    d = load_config(config, sets).to_dict()
    for key, value in OMITTED_AT.items():
        section, name = key.split(".")
        if d.get(section, {}).get(name) == value:
            d[section].pop(name)
    return d


def run(src: Path, settings_file: Path, out: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(src), "CUDA_VISIBLE_DEVICES": "",
           "HF_HUB_OFFLINE": "1", "PYTHON_COLORS": "0", "NO_COLOR": "1"}
    return subprocess.run([sys.executable, "-m", "grpo", "run", str(settings_file),
                           "--no-probes", "--set", f"experiment.output_dir={out}"],
                          cwd=out, env=env, capture_output=True, text=True)


def compare(a: Path, b: Path) -> dict:
    import torch
    out = {}
    ta = torch.load(a / "adapter.pt", map_location="cpu")
    tb = torch.load(b / "adapter.pt", map_location="cpu")
    ta, tb = (t.get("state_dict", t) if isinstance(t, dict) else t for t in (ta, tb))
    out["adapter"] = (ta.keys() == tb.keys()
                      and all(torch.equal(ta[k], tb[k]) for k in ta))
    ja, jb = (json.loads((d / "train.json").read_text()) for d in (a, b))
    out["history"] = ja["history"] == jb["history"]
    out["samples"] = ja.get("samples") == jb.get("samples")
    ea, eb = (json.loads((d / "eval_after.json").read_text()) for d in (a, b))
    out["evaluation"] = (ea.get("records") == eb.get("records")
                         and {k: v for k, v in ea.items() if k not in ("records", "eval_sec")}
                         == {k: v for k, v in eb.items() if k not in ("records", "eval_sec")})
    return out


def changed_files(ref: str) -> list:
    r = subprocess.run(["git", "diff", "--name-only", ref, "--", "src"], cwd=ROOT,
                       capture_output=True, text=True)
    return r.stdout.split() if r.returncode == 0 else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ref", nargs="?", help="earlier git commit, branch or tag")
    ap.add_argument("--ref-src", help="an earlier src/ directory instead of a commit")
    ap.add_argument("--config", default=str(ROOT / "configs" / "cpu_smoke.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--json", help="write the result here as JSON")
    args = ap.parse_args(argv)
    if bool(args.ref) == bool(args.ref_src):
        ap.error("give REF or --ref-src, not both")
    sets = ["model.loader=tiny", "model.load_in_4bit=false", "evaluation.probes=false", *args.set]
    tmp = Path(tempfile.mkdtemp(prefix="same_training_"))
    worktree = None
    result = dict(ref=args.ref or args.ref_src, settings=sets, identical=False)
    try:
        if args.ref:
            worktree = tmp / "ref"
            r = subprocess.run(["git", "worktree", "add", "--detach", str(worktree), args.ref],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                result["error"] = f"cannot check out {args.ref}: {r.stderr.strip()}"
                return _finish(result, args, 2)
            ref_src = worktree / "src"
            result["changed_files"] = changed_files(args.ref)
        else:
            ref_src = Path(args.ref_src).resolve()
        settings = resolved_settings(args.config, sets)
        settings_file = tmp / "settings.yaml"
        import yaml
        settings_file.write_text(yaml.safe_dump(settings, sort_keys=False))
        dirs = {}
        for name, src in (("reference", ref_src), ("current", ROOT / "src")):
            out = tmp / name
            out.mkdir()
            r = run(src, settings_file, out)
            if r.returncode != 0:
                result["error"] = f"the {name} code failed:\n{r.stderr[-3000:]}"
                return _finish(result, args, 2)
            dirs[name] = out / settings["experiment"]["name"]
        result["checks"] = compare(dirs["reference"], dirs["current"])
        result["identical"] = all(result["checks"].values())
        return _finish(result, args, 0 if result["identical"] else 1)
    finally:
        if worktree is not None:
            subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=ROOT,
                           capture_output=True)
        shutil.rmtree(tmp, ignore_errors=True)


def _finish(result: dict, args, code: int) -> int:
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
    if "error" in result:
        print(f"could not compare: {result['error']}")
    else:
        verdict = "IDENTICAL" if result["identical"] else "DIFFERENT"
        print(f"{verdict}: " + ", ".join(f"{k} {'same' if v else 'differs'}"
                                         for k, v in result["checks"].items()))
    if result.get("changed_files"):
        print("files changed under src/ since the reference: " + ", ".join(result["changed_files"]))
    return code


if __name__ == "__main__":
    sys.exit(main())
