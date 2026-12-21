"""Strict typed YAML configuration for reproducible experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Type, TypeVar

import yaml

T = TypeVar("T")


def _strict_fields(config_type: Type[T], raw: Mapping[str, Any]) -> T:
    """Construct a dataclass while rejecting misspelled or legacy config fields."""
    import dataclasses

    valid = {item.name for item in dataclasses.fields(config_type)}
    unknown = set(raw) - valid
    if unknown:
        raise ValueError(f"Unknown {config_type.__name__} fields: {sorted(unknown)}")
    return config_type(**dict(raw))


@dataclass
class ModelConfig:
    """Model, device, dtype, and transformer-scoping configuration."""

    family: str = "toy"
    model_id: Optional[str] = None
    revision: Optional[str] = None
    device: str = "cpu"
    dtype: str = "float32"
    cache_dir: Optional[str] = None
    max_sequence_length: int = 128
    height: int = 512
    width: int = 512
    latent_channels: Optional[int] = None
    latent_shape: List[int] = field(default_factory=lambda: [4, 4])
    hidden_dim: int = 16
    prompt_dim: int = 8
    num_blocks: int = 2
    num_heads: int = 2
    target_block_patterns: List[str] = field(default_factory=list)
    projection_names: List[str] = field(
        default_factory=lambda: [
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "attn.out_proj",
            "ff.net.0.proj",
            "ff.net.2",
            "ffn.0",
            "ffn.2",
            "linear1",
            "linear2",
            "out_proj",
        ]
    )
    gradient_checkpointing: bool = False


@dataclass
class SelectorConfig:
    """Single-variable coreset selector configuration."""

    strategy: str = "boundary_velocity"
    k: int = 2
    candidate_groups: List[str] = field(default_factory=lambda: ["hard_neighbour_retain"])
    diversity_lambda: float = 0.25


@dataclass
class SensitivityConfig:
    """DiT-block and sigma-window sensitivity profiling configuration."""

    enabled: bool = True
    timesteps: List[float] = field(default_factory=lambda: [0.25, 0.5, 0.75])
    windows: List[List[float]] = field(default_factory=lambda: [[0.0, 0.5], [0.5, 1.0]])
    top_k_blocks: int = 1
    anchor_prompt: str = ""


@dataclass
class UnlearnerConfig:
    """Optimization and mergeable-patch configuration."""

    strategy: str = "surgical_lora"
    steps: int = 2
    learning_rate: float = 0.001
    rank: int = 2
    retain_weight: float = 1.0
    negative_guidance: float = 1.0
    batch_size: int = 1
    projection_names: List[str] = field(default_factory=list)
    target_blocks: List[str] = field(default_factory=list)
    timestep_window: Optional[List[float]] = None
    closed_form_ridge: float = 0.001


@dataclass
class EvaluationConfig:
    """Default sampling and pluggable evaluation configuration."""

    inference_steps: int = 2
    guidance_scale: float = 1.0
    scorer: str = "velocity"
    scorer_model_id: Optional[str] = None
    scorer_factory: Optional[str] = None
    structure_hook: Optional[str] = None
    contact_sheets: bool = True


@dataclass
class ResurrectionConfig:
    """Post-deployment transform sweep configuration."""

    enabled: bool = True
    guidance_scales: List[float] = field(default_factory=lambda: [1.0, 2.0])
    inference_steps: List[int] = field(default_factory=lambda: [2, 4])
    paraphrases: bool = True
    quantization_backend: str = "torchao"
    quantization_modes: List[str] = field(default_factory=lambda: ["int8"])


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration; only intended ablation fields may vary."""

    experiment_name: str = "erasus_run"
    seed: int = 42
    deterministic: bool = True
    output_root: str = "runs"
    prompt_set: str = "experiments/prompt_sets/sample_concept_split.yaml"
    model: ModelConfig = field(default_factory=ModelConfig)
    selector: SelectorConfig = field(default_factory=SelectorConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    unlearner: UnlearnerConfig = field(default_factory=UnlearnerConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    resurrection: ResurrectionConfig = field(default_factory=ResurrectionConfig)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExperimentConfig":
        """Build a fully typed config and reject unknown fields at every level."""
        if "config" in raw:
            unknown = set(raw) - {"config", "environment"}
            if unknown:
                raise ValueError(f"Unknown resolved-config fields: {sorted(unknown)}")
            raw = raw["config"]
        valid = {item.name for item in dataclasses_fields(cls)}
        unknown = set(raw) - valid
        if unknown:
            raise ValueError(f"Unknown ExperimentConfig fields: {sorted(unknown)}")
        values = dict(raw)
        for name, nested in (
            ("model", ModelConfig),
            ("selector", SelectorConfig),
            ("sensitivity", SensitivityConfig),
            ("unlearner", UnlearnerConfig),
            ("evaluation", EvaluationConfig),
            ("resurrection", ResurrectionConfig),
        ):
            if name in values:
                values[name] = _strict_fields(nested, values[name])
        config = cls(**values)
        config.validate()
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load direct or resolved-wrapped YAML from ``path``."""
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, Mapping):
            raise TypeError("Experiment YAML must contain a mapping")
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        """Return a YAML-safe nested dictionary."""
        return asdict(self)

    def validate(self) -> None:
        """Fail early on invalid scopes, budgets, dtypes, and sampler sweeps."""
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.model.family not in {"toy", "flux", "sd3", "auto"}:
            raise ValueError("model.family must be toy, flux, sd3, or auto")
        if self.model.family != "toy" and not self.model.model_id:
            raise ValueError("model.model_id is required for a real Diffusers adapter")
        if self.selector.strategy not in {"random", "clip_diverse", "boundary_velocity"}:
            raise ValueError("Unknown selector strategy")
        if self.selector.k <= 0:
            raise ValueError("selector.k must be positive")
        if self.selector.diversity_lambda < 0:
            raise ValueError("selector.diversity_lambda must be non-negative")
        if self.unlearner.strategy not in {"surgical_lora", "flow_esd", "closed_form"}:
            raise ValueError("Unknown unlearner strategy")
        if self.unlearner.steps <= 0 or self.unlearner.rank <= 0:
            raise ValueError("unlearner.steps and rank must be positive")
        if self.unlearner.batch_size <= 0:
            raise ValueError("unlearner.batch_size must be positive")
        if self.unlearner.learning_rate <= 0:
            raise ValueError("unlearner.learning_rate must be positive")
        if self.unlearner.retain_weight < 0 or self.unlearner.negative_guidance < 0:
            raise ValueError("retain_weight and negative_guidance must be non-negative")
        if self.unlearner.closed_form_ridge <= 0:
            raise ValueError("unlearner.closed_form_ridge must be positive")
        if self.evaluation.inference_steps <= 0:
            raise ValueError("evaluation.inference_steps must be positive")
        if self.evaluation.guidance_scale < 1.0:
            raise ValueError("evaluation.guidance_scale must be >= 1 for consistent CFG")
        if any(int(steps) <= 0 for steps in self.resurrection.inference_steps):
            raise ValueError("Resurrection inference steps must be positive")
        if any(scale < 1.0 for scale in self.resurrection.guidance_scales):
            raise ValueError("Resurrection guidance scales must be >= 1 for consistent CFG")
        if self.resurrection.quantization_backend not in {
            "auto",
            "torchao",
            "bitsandbytes",
            "none",
        }:
            raise ValueError("Unknown quantization backend")
        if any(
            mode not in {"fp8", "int8", "int4"} for mode in self.resurrection.quantization_modes
        ):
            raise ValueError("Quantization modes must be fp8, int8, or int4")
        for sigma in self.sensitivity.timesteps:
            _validate_sigma(sigma)
        for window in self.sensitivity.windows:
            _validate_window(tuple(window))
        if self.unlearner.timestep_window is not None:
            _validate_window(tuple(self.unlearner.timestep_window))
        if self.sensitivity.top_k_blocks <= 0:
            raise ValueError("sensitivity.top_k_blocks must be positive")


def dataclasses_fields(config_type: Type[T]) -> Tuple[Any, ...]:
    """Import dataclasses lazily to keep the strict helper easy to scan."""
    import dataclasses

    return tuple(dataclasses.fields(config_type))


def _validate_sigma(sigma: float) -> None:
    if not 0.0 <= float(sigma) <= 1.0:
        raise ValueError(f"Sigma must be in [0, 1], got {sigma}")


def _validate_window(window: Tuple[float, float]) -> None:
    if len(window) != 2:
        raise ValueError(f"A timestep window needs two endpoints, got {window}")
    _validate_sigma(window[0])
    _validate_sigma(window[1])
    if window[0] >= window[1]:
        raise ValueError(f"Timestep window must be increasing, got {window}")
