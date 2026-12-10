"""Seeding, RNG snapshots and small file helpers."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Callable, Dict, Union

import numpy as np

PathLike = Union[str, Path]


def set_seed(seed: int) -> None:
    """Seed every RNG source.

    Bitwise determinism is not achievable with sampled generation on GPU: this
    makes runs comparable, not identical. Greedy evaluation is deterministic.
    """
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(obj: Any, path: PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=float)


def load_json(path: PathLike) -> Any:
    with open(path) as f:
        return json.load(f)


def file_sha256(path: PathLike, length: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


# ------------------------------------------------------------------ resumable state
def atomic_write(path: PathLike, write: Callable[[str], None]) -> None:
    """Write through a temporary file in the same directory, flush it to disk, then
    rename it over ``path``. A crash mid-write (a Colab disconnect) leaves the old
    file intact instead of a truncated one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        write(str(tmp))
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def save_json_atomic(obj: Any, path: PathLike) -> None:
    def write(p: str) -> None:
        with open(p, "w") as f:
            json.dump(obj, f, indent=1, default=float)
    atomic_write(path, write)


def rng_state() -> Dict[str, Any]:
    """Every RNG the code draws from, as plain Python values (JSON- and
    ``torch.load(weights_only=True)``-safe), so a resumed run continues with the
    random numbers an uninterrupted run would have drawn."""
    import torch

    name, keys, pos, has_gauss, gauss = np.random.get_state()
    version, internal, gauss_next = random.getstate()
    return dict(python=[version, list(internal), gauss_next],
                numpy=[name, keys.tolist(), int(pos), int(has_gauss), float(gauss)],
                torch=torch.get_rng_state().tolist(),
                cuda=[s.tolist() for s in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available() else [])


def set_rng_state(state: Dict[str, Any]) -> None:
    import torch

    version, internal, gauss_next = state["python"]
    random.setstate((version, tuple(internal), gauss_next))
    name, keys, pos, has_gauss, gauss = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, gauss))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    if state.get("cuda") and torch.cuda.is_available():
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([torch.tensor(s, dtype=torch.uint8)
                                          for s in state["cuda"]])
