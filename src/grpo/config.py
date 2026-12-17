"""Configuration: typed, nested, frozen dataclasses loaded from YAML.

One section per subsystem, so a change to one part of an experiment is a
change to one block of YAML:

    experiment  run name, output directory, training seed
    model       which policy to load and how (LoRA, quantisation)
    task        which dataset/verifier, its version and split
    reward      the weighted reward components
    algorithm   GRPO settings: group size, advantage estimator, loss, clip, KL
    sampling    rollout decoding for training (on-policy by default)
    training    steps, optimiser, question schedule
    evaluation  held-out size, pass@k samples, its own decoding, telemetry constants, probes

A YAML file may start with ``extends: other.yaml`` and list only what differs.
Overrides use dotted keys (``algorithm.mu=4``). Unknown keys are errors, so a
misspelled setting can never be silently ignored.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    Mapping,
    Optional,
    Tuple,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import yaml


class ConfigError(ValueError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


# --------------------------------------------------------------------------- sections
@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "run"                 # run directory name (defaults to the config file's stem)
    output_dir: str = "results"       # runs are written to <output_dir>/<name>/
    seed: int = 42                    # training RNG: rollout sampling, LoRA A initialisation


DTYPES = ("auto", "float32", "float16", "bfloat16")


@dataclass(frozen=True)
class ModelConfig:
    loader: str = "hf_lora"           # registered model loader: hf_lora | tiny (CPU stand-in)
    name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    revision: Optional[str] = None    # Hugging Face commit to load; None = the latest. The run
                                      # manifest records the commit actually loaded either way
    load_in_4bit: bool = True         # NF4 base weights (QLoRA)
    dtype: str = "auto"               # dtype of the weights that are not 4-bit (all of them when
                                      # load_in_4bit is false): auto = the checkpoint's (bf16
                                      # for Qwen2.5) | float32 | float16 | bfloat16
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0         # > 0 breaks rho == 1 at mu = 1 (see docs/LESSONS.md)
    target_modules: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj")

    def __post_init__(self) -> None:
        _require(self.lora_r >= 1, "model.lora_r must be >= 1")
        _require(0.0 <= self.lora_dropout < 1.0, "model.lora_dropout must be in [0, 1)")
        _require(self.dtype in DTYPES, f"model.dtype must be one of {DTYPES}")


@dataclass(frozen=True)
class TaskConfig:
    name: str = "financial"           # registered task
    version: int = 2                  # financial: 1 = generator used for Run 6, 2 = labels fixed
    size: int = 500                   # questions generated
    train_pool: int = 400             # indices [0, train_pool) train; the rest are held out
    seed: int = 42                    # dataset generator seed
    tolerance_mode: str = "relative"  # relative: within max(rel_tolerance * |answer|, floor);
                                      # absolute: a fixed amount per answer type (Run 6)
    rel_tolerance: float = 0.005      # relative mode: share of the answer accepted (0.5%)
    tolerance: Dict[str, float] = field(default_factory=dict)   # per answer type overrides of
                                      # the floor (relative) or the fixed amount (absolute)
    dedup_eval: bool = True           # skip held-out questions that repeat a training question
    strict_format: bool = True        # format = an "Answer: <number>" the strict parser reads;
                                      # false = the tag alone, as in Run 6
    legacy_parser: bool = False       # true = Run 6's number parser: "1,234.50" read as 1,
                                      # a Unicode minus dropped

    def __post_init__(self) -> None:
        _require(0 < self.train_pool < self.size, "task.train_pool must be inside (0, task.size)")
        _require(self.tolerance_mode in ("relative", "absolute"),
                 "task.tolerance_mode must be relative or absolute")
        _require(0 <= self.rel_tolerance < 1, "task.rel_tolerance must be in [0, 1)")


@dataclass(frozen=True)
class RewardComponentConfig:
    name: str                         # registered reward component
    weight: float = 1.0
    params: Dict[str, Any] = field(default_factory=dict)


def _default_components() -> Tuple[RewardComponentConfig, ...]:
    return (RewardComponentConfig("correct_graded", 1.0, {"lam": 0.3, "kappa": 0.2}),
            RewardComponentConfig("format", 0.1, {}))


@dataclass(frozen=True)
class RewardConfig:
    components: Tuple[RewardComponentConfig, ...] = field(default_factory=_default_components)

    def __post_init__(self) -> None:
        _require(len(self.components) > 0, "reward.components must not be empty")
        names = [c.name for c in self.components]
        _require(len(names) == len(set(names)), f"reward.components has duplicates: {names}")


@dataclass(frozen=True)
class AlgorithmConfig:
    group_size: int = 6               # G: sampled answers per question
    advantage: str = "group_std"      # registered advantage estimator
    loss: str = "grpo"                # registered loss
    epsilon: float = 0.2              # clip range
    beta: float = 0.04                # KL coefficient
    mu: int = 1                       # inner epochs per rollout group
    loss_normalisation: str = "answer"  # answer (GRPO), token (DAPO) or constant (Dr. GRPO)
    kl_estimator: str = "k3"          # KL gradient: k3 (GRPO; forward KL's), k2 (KL(pi || ref)'s)

    def __post_init__(self) -> None:
        _require(self.group_size >= 2,
                 "algorithm.group_size must be >= 2 (advantages need a spread)")
        _require(self.mu >= 1, "algorithm.mu must be >= 1")
        _require(0.0 < self.epsilon < 1.0, "algorithm.epsilon must be in (0, 1)")
        _require(self.beta >= 0.0, "algorithm.beta must be >= 0")
        _require(self.loss_normalisation in ("answer", "token", "constant"),
                 "algorithm.loss_normalisation must be answer, token or constant")
        _require(self.kl_estimator in ("k3", "k2"), "algorithm.kl_estimator must be k3 or k2")


@dataclass(frozen=True)
class SamplingConfig:
    """How answers are decoded. The defaults sample from the policy exactly.

    The GRPO loss scores answers with the policy's full, unfiltered probabilities,
    so rollouts must come from that same distribution: temperature 1 and no
    top-p, top-k or repetition-penalty filter. Every value is passed to
    ``generate`` explicitly, because Hugging Face fills in whatever a call leaves
    out from the model's own ``generation_config`` (Qwen2.5-Instruct ships top-k
    and a repetition penalty), and an unset top-k falls back to the library
    default of 50. ``inherit_model_defaults: true`` reproduces the calls made
    before v2.1 (temperature and top-p only), for reproducing Run 6.
    """
    temperature: float = 1.0          # the only source of exploration
    top_p: float = 1.0                # 1 = off
    top_k: int = 0                    # 0 = off
    repetition_penalty: float = 1.0   # 1 = off
    inherit_model_defaults: bool = False
    max_new_tokens: int = 160

    def __post_init__(self) -> None:
        _require(self.temperature > 0.0, "temperature must be > 0")
        _require(0.0 < self.top_p <= 1.0, "top_p must be in (0, 1]")
        _require(self.top_k >= 0, "top_k must be >= 0 (0 = off)")
        _require(self.repetition_penalty > 0.0, "repetition_penalty must be > 0 (1 = off)")
        _require(self.max_new_tokens >= 1, "max_new_tokens must be >= 1")

    @property
    def on_policy(self) -> bool:
        """True iff sampling draws from the policy's own distribution."""
        return (not self.inherit_model_defaults and self.temperature == 1.0
                and self.top_p == 1.0 and self.top_k == 0 and self.repetition_penalty == 1.0)


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 60                   # optimizer updates
    questions_per_step: int = 1       # B: questions per update (G answers each); the update is
                                      # the mean of their GRPO gradients. 1 = the original
                                      # one-question update. A run sees steps * B questions
    lr: float = 1.0e-5
    grad_clip: float = 1.0
    schedule_seed: int = 1234         # fixed question order shared by every run (paired runs)
    window: int = 15                  # log interval and window for trend summaries
    max_nonfinite_steps: int = 3      # NaN/inf loss or gradient: the update is skipped; the run
                                      # stops once more than this many steps were skipped so
    checkpoint_every: int = 10        # save the training state every N steps so an interrupted
                                      # run resumes there (0: never); does not change results

    def __post_init__(self) -> None:
        _require(self.steps >= 1, "training.steps must be >= 1")
        _require(self.questions_per_step >= 1, "training.questions_per_step must be >= 1")
        _require(self.lr > 0.0, "training.lr must be > 0")
        _require(self.window >= 1, "training.window must be >= 1")
        _require(self.max_nonfinite_steps >= 0, "training.max_nonfinite_steps must be >= 0")
        _require(self.checkpoint_every >= 0, "training.checkpoint_every must be >= 0")


@dataclass(frozen=True)
class EvaluationConfig:
    n: int = 60                       # held-out questions (greedy)
    k: int = 6                        # samples per question for pass@k; 0 disables
    # Decoding for evaluation, independent of training's ``sampling`` so that changing
    # how training explores never moves the yardstick. Greedy uses max_new_tokens and
    # repetition_penalty; pass@k and the probes' samples use all of it.
    decoding: SamplingConfig = field(default_factory=SamplingConfig)
    k_questions: int = 60             # pass@k on the first k_questions only (0 = all n): on a
                                      # T4, sampling k answers costs several greedy evaluations
    seed: int = 42                    # pass@k sampling. Separate from experiment.seed, so every
                                      # training seed is measured with the same draws and a seed
                                      # sweep shares one base-model evaluation
    telemetry_lam: float = 0.3        # FIXED partial-credit measurement stick: never vary it
    telemetry_kappa: float = 0.2      # between runs that are compared
    probes: bool = True               # run the base-vs-trained question probe after training
    show: int = 2                     # completions printed per evaluation
    save_every: int = 10              # save evaluation progress every N questions so an
                                      # interrupted evaluation resumes (0: never); no effect on
                                      # results
    batch_size: int = 1               # answers generated per call, left-padded: that many
                                      # greedy questions, and batch_size // k questions' pass@k
                                      # samples. 1 is the original one-at-a-time evaluation.
                                      # Greedy answers are the same up to float rounding (a
                                      # near-tie can flip); samples are another draw. Part of
                                      # the evaluation's fingerprint
    curve_every: int = 0              # held-out mini-test every N training steps, plus before
                                      # step 1 and after the last: the progress chart in
                                      # train.json ("curve"). 0 = off. Training is identical
                                      # either way (the mini-test's random numbers are isolated)
    curve_n: int = 64                 # questions per mini-test: the first curve_n held out
    curve_k: int = 4                  # samples per question in a mini-test (0: greedy only)

    def __post_init__(self) -> None:
        _require(self.n >= 1, "evaluation.n must be >= 1")
        _require(self.save_every >= 0, "evaluation.save_every must be >= 0")
        _require(self.batch_size >= 1, "evaluation.batch_size must be >= 1")
        _require(self.curve_every >= 0, "evaluation.curve_every must be >= 0 (0 = off)")
        _require(self.curve_n >= 1, "evaluation.curve_n must be >= 1")
        _require(not self.curve_every or self.curve_n <= self.n,
                 "evaluation.curve_n must be <= evaluation.n with the progress chart on: the "
                 "mini-test uses the first curve_n held-out questions")
        _require(self.curve_k >= 0, "evaluation.curve_k must be >= 0")
        # Hugging Face applies a repetition penalty to every token in the row, the left
        # padding included, and Qwen's pad token is also a stop token: batched answers
        # could then differ from one-at-a-time answers. inherit_model_defaults brings in
        # the model's own penalty (Qwen2.5-Instruct: 1.1).
        _require(self.batch_size == 1 or (self.decoding.repetition_penalty == 1.0
                                          and not self.decoding.inherit_model_defaults),
                 "evaluation.batch_size > 1 needs evaluation.decoding without a repetition "
                 "penalty (repetition_penalty: 1.0, inherit_model_defaults: false): the "
                 "penalty would count the padding of a batch as generated text")
        _require(self.k >= 0, "evaluation.k must be >= 0")
        _require(self.k_questions >= 0, "evaluation.k_questions must be >= 0")


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def __post_init__(self) -> None:
        _require(self.evaluation.n <= self.task.size - self.task.train_pool,
                 "evaluation.n exceeds the held-out pool (task.size - task.train_pool)")

    # ------------------------------------------------------------------ helpers
    def to_dict(self) -> dict:
        return _plain(dataclasses.asdict(self))

    def with_overrides(self, overrides: Union[Mapping[str, Any], Iterable[str]]) -> "Config":
        """A new Config with dotted-key overrides applied (``{"algorithm.mu": 4}``)."""
        return from_dict(apply_overrides(self.to_dict(), overrides))


# Settings that only decide how often progress is saved: they never change a result, so
# they are left out of every fingerprint (changing them must not invalidate a cache).
RESUME_ONLY = ("training.checkpoint_every", "evaluation.save_every")
# Settings added after results were cached, at the value that reproduces the behaviour from
# before they existed: left out of the fingerprint at that value, so those caches stay valid.
OMITTED_AT = {"model.dtype": "auto", "evaluation.batch_size": 1, "training.questions_per_step": 1,
              "algorithm.loss_normalisation": "answer", "algorithm.kl_estimator": "k3"}


def fingerprint_of(cfg: "Config", keys: Iterable[str], extra: Optional[dict] = None) -> str:
    """Short hash of selected settings (``"model"`` or ``"model.name"``): the cache
    key of a pipeline stage. A stage is reused only if every setting that can
    change its output is unchanged."""
    d = cfg.to_dict()
    for key in RESUME_ONLY:
        section, name = key.split(".")
        d[section].pop(name, None)
    omitted = set()
    for key, value in OMITTED_AT.items():
        section, name = key.split(".")
        if d[section].get(name) == value:
            d[section].pop(name)
            omitted.add(key)
    picked: Dict[str, Any] = {}
    for key in keys:
        if key in omitted:          # named on its own, at its old value: hash as before it existed
            continue
        node: Any = d
        for part in key.split("."):
            node = node[part]
        picked[key] = node
    if extra:
        picked["_extra"] = extra
    blob = json.dumps(picked, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- building
def _plain(obj: Any) -> Any:
    """Tuples -> lists so the dict round-trips through YAML/JSON unchanged."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _convert(tp: Any, value: Any, where: str) -> Any:
    origin, args = get_origin(tp), get_args(tp)
    if origin is Union:                                        # Optional[X]
        if value is None:
            return None
        tp = next(a for a in args if a is not type(None))
        origin, args = get_origin(tp), get_args(tp)
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, where)
    if origin in (tuple, Tuple):
        _require(isinstance(value, (list, tuple)), f"{where}: expected a list")
        return tuple(_convert(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
    if origin in (dict, Dict):
        _require(isinstance(value, dict), f"{where}: expected a mapping")
        return dict(value)
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if tp is float and isinstance(value, str):                 # YAML reads "1e-5" as a string
        try:
            return float(value)
        except ValueError:
            pass
    if tp in (int, float, str, bool):
        _require(isinstance(value, tp) and not (tp is int and isinstance(value, bool)),
                 f"{where}: expected {tp.__name__}, got {value!r}")
    return value


def _build(cls: Any, data: Any, where: str) -> Any:
    if data is None:
        data = {}
    _require(isinstance(data, dict), f"{where}: expected a mapping, got {type(data).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    _require(not unknown,
             f"{where}: unknown setting(s) {sorted(unknown)}; allowed: {sorted(names)}")
    hints = get_type_hints(cls)
    kwargs = {k: _convert(hints[k], v, f"{where}.{k}") for k, v in data.items()}
    try:
        return cls(**kwargs)
    except TypeError as e:                                     # e.g. a required field missing
        raise ConfigError(f"{where}: {e}") from None
    except ConfigError as e:
        # A section used in several places (SamplingConfig) reports bare field names;
        # qualify them with where they were found ("evaluation.decoding.top_p ...").
        msg, section = str(e), where.split(".", 1)[-1]
        if where == "config" or msg.startswith(section.split(".")[0] + "."):
            raise
        raise ConfigError(f"{section}.{msg}") from None


def from_dict(data: Mapping[str, Any]) -> Config:
    return _build(Config, dict(data), "config")


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read_yaml(path: Path, seen: Tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    _require(path not in seen, f"circular 'extends' at {path}")
    _require(path.exists(), f"config file not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    _require(isinstance(data, dict), f"{path}: top level must be a mapping")
    parent = data.pop("extends", None)
    if parent:
        return _deep_merge(_read_yaml(path.parent / parent, seen + (path,)), data)
    return data


def parse_override(item: str) -> Tuple[str, Any]:
    _require("=" in item, f"override {item!r} must look like section.key=value")
    key, value = item.split("=", 1)
    return key.strip(), yaml.safe_load(value)


def apply_overrides(data: dict, overrides: Union[Mapping[str, Any], Iterable[str], None]) -> dict:
    data = copy.deepcopy(data)
    items = overrides.items() if isinstance(overrides, Mapping) else \
        (parse_override(o) for o in (overrides or []))
    for key, value in items:
        node = data
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            _require(isinstance(node, dict), f"override {key!r}: {p!r} is not a section")
        node[parts[-1]] = value
    return data


def load_config(path: Union[str, Path, None] = None, overrides=None) -> Config:
    """Read a YAML config (following ``extends``), apply overrides, validate.

    ``experiment.name`` defaults to the config file's stem, so every config
    file gets its own run directory unless it names one.
    """
    raw = _read_yaml(Path(path)) if path else {}
    if path and "name" not in (raw.get("experiment") or {}):
        raw.setdefault("experiment", {})["name"] = Path(path).stem
    cfg = from_dict(apply_overrides(raw, overrides))
    check_registered(cfg)
    return cfg


def check_registered(cfg: Config) -> None:
    """Every named component must exist before any GPU time is spent."""
    from .algorithm import ADVANTAGES, LOSSES
    from .data import TASKS
    from .model import MODEL_LOADERS
    from .rewards import REWARD_COMPONENTS

    checks = [(TASKS, cfg.task.name, "task.name"),
              (ADVANTAGES, cfg.algorithm.advantage, "algorithm.advantage"),
              (LOSSES, cfg.algorithm.loss, "algorithm.loss"),
              (MODEL_LOADERS, cfg.model.loader, "model.loader")]
    checks += [(REWARD_COMPONENTS, c.name, "reward.components") for c in cfg.reward.components]
    for reg, name, where in checks:
        _require(name in reg, f"{where}: unknown {reg.kind} {name!r}; registered: {reg.names()}")
