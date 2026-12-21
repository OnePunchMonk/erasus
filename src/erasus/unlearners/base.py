"""Mergeable patch artifacts and shared flow-suppression training utilities."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from erasus.core.config import UnlearnerConfig
from erasus.core.types import PromptEncoding, TrajectorySample, encoding_for
from erasus.models.base import FlowDiTAdapter, resolve_projections


@dataclass
class PatchArtifact:
    """Serializable dense or low-rank edits for named Linear projections.

    Low-rank tensors use ``<module>::lora_a`` and ``<module>::lora_b`` keys; dense
    tensors use ``<module>::weight``. Original weights are captured only in host memory
    when attached/merged, so unmerge can restore them exactly without bloating the file.
    """

    kind: str
    tensors: Dict[str, torch.Tensor]
    target_modules: List[str]
    blocks: List[str]
    timestep_window: Tuple[float, float]
    rank: Optional[int] = None
    scaling: float = 1.0
    metadata: Dict[str, object] = field(default_factory=dict)
    version: int = 1
    _original_weights: Dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    _hooks: Dict[str, object] = field(default_factory=dict, repr=False)
    _attached: bool = field(default=False, repr=False)
    _merged: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in {"low_rank", "dense"}:
            raise ValueError("Patch kind must be low_rank or dense")
        if not self.target_modules:
            raise ValueError("A patch must target at least one module")
        if self.kind == "low_rank" and (self.rank is None or self.rank <= 0):
            raise ValueError("A low-rank patch requires a positive rank")
        expected = {
            f"{name}::{suffix}"
            for name in self.target_modules
            for suffix in (("lora_a", "lora_b") if self.kind == "low_rank" else ("weight",))
        }
        if set(self.tensors) != expected:
            missing = sorted(expected - set(self.tensors))
            extra = sorted(set(self.tensors) - expected)
            raise ValueError(f"Patch tensor keys mismatch; missing={missing}, extra={extra}")

    @property
    def attached(self) -> bool:
        """Whether low-rank/dense forward hooks are currently active."""
        return self._attached

    @property
    def merged(self) -> bool:
        """Whether dense deltas are currently merged into module weights."""
        return self._merged

    def attach(self, adapter: FlowDiTAdapter) -> None:
        """Attach non-destructive forward hooks for patched-model evaluation."""
        if self._attached or self._merged:
            raise RuntimeError("Patch is already attached or merged")
        self._capture_original_weights(adapter)
        try:
            for name in self.target_modules:
                module = _linear(adapter, name)
                if self.kind == "low_rank":
                    a = self.tensors[f"{name}::lora_a"]
                    b = self.tensors[f"{name}::lora_b"]
                    _validate_low_rank_shapes(module, a, b, self.rank)
                    handle = module.register_forward_hook(_low_rank_hook(a, b, self.scaling))
                else:
                    delta = self.tensors[f"{name}::weight"]
                    _validate_dense_shape(module, delta)
                    handle = module.register_forward_hook(_dense_hook(delta))
                self._hooks[name] = handle
            self._attached = True
        except Exception:
            self._remove_hooks()
            raise

    def merge(self, adapter: FlowDiTAdapter) -> None:
        """Merge deltas into Linear weights, preserving exact host copies for unmerge."""
        if self._merged:
            raise RuntimeError("Patch is already merged")
        self._remove_hooks()
        self._attached = False
        self._capture_original_weights(adapter)
        with torch.no_grad():
            for name in self.target_modules:
                module = _linear(adapter, name)
                weight = module.weight
                if self.kind == "low_rank":
                    a = self.tensors[f"{name}::lora_a"].to(weight.device, weight.dtype)
                    b = self.tensors[f"{name}::lora_b"].to(weight.device, weight.dtype)
                    _validate_low_rank_shapes(module, a, b, self.rank)
                    delta = self.scaling * (b @ a)
                else:
                    delta = self.tensors[f"{name}::weight"].to(weight.device, weight.dtype)
                    _validate_dense_shape(module, delta)
                weight.add_(delta)
        self._merged = True

    def unmerge(self, adapter: FlowDiTAdapter) -> None:
        """Remove hooks and restore the exact pre-patch weights from host copies."""
        self._remove_hooks()
        self._attached = False
        if not self._original_weights:
            raise RuntimeError("No original weights are captured; attach or merge first")
        with torch.no_grad():
            for name, original in self._original_weights.items():
                weight = _linear(adapter, name).weight
                weight.copy_(original.to(device=weight.device, dtype=weight.dtype))
        self._original_weights = {}
        self._merged = False

    def save(self, path: str | Path) -> None:
        """Save tensors and JSON metadata in one deterministic safetensors file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "kind": self.kind,
            "target_modules": self.target_modules,
            "blocks": self.blocks,
            "timestep_window": list(self.timestep_window),
            "rank": self.rank,
            "scaling": self.scaling,
            "metadata": self.metadata,
        }
        tensors = {
            key: value.detach().cpu().contiguous().clone()
            for key, value in sorted(self.tensors.items())
        }
        save_file(
            tensors,
            str(destination),
            metadata={"erasus_patch": json.dumps(payload, sort_keys=True)},
        )

    @classmethod
    def load(cls, path: str | Path) -> "PatchArtifact":
        """Load a patch without applying it to a model."""
        source = Path(path)
        with safe_open(str(source), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if "erasus_patch" not in metadata:
            raise ValueError("File does not contain erasus_patch metadata")
        payload = json.loads(metadata["erasus_patch"])
        return cls(
            version=int(payload["version"]),
            kind=payload["kind"],
            tensors=load_file(str(source), device="cpu"),
            target_modules=list(payload["target_modules"]),
            blocks=list(payload["blocks"]),
            timestep_window=tuple(payload["timestep_window"]),
            rank=payload["rank"],
            scaling=float(payload["scaling"]),
            metadata=payload["metadata"],
        )

    def _capture_original_weights(self, adapter: FlowDiTAdapter) -> None:
        if self._original_weights:
            return
        self._original_weights = {
            name: _linear(adapter, name).weight.detach().cpu().clone()
            for name in self.target_modules
        }

    def _remove_hooks(self) -> None:
        for handle in self._hooks.values():
            handle.remove()
        self._hooks = {}


@dataclass
class UnlearnContext:
    """Fixed data and scope shared by all unlearning baselines."""

    samples: Mapping[str, TrajectorySample]
    encodings: Mapping[str, PromptEncoding]
    forget_ids: Sequence[str]
    retain_ids: Sequence[str]
    anchor_encoding: PromptEncoding
    config: UnlearnerConfig
    target_blocks: Sequence[str]
    projection_names: Sequence[str]
    timestep_window: Tuple[float, float]
    sigmas: Sequence[float]


class BaseUnlearner(Protocol):
    """Train and return a serializable patch while restoring the input model."""

    def unlearn(self, adapter: FlowDiTAdapter, context: UnlearnContext) -> PatchArtifact:
        """Return a patch artifact and leave ``adapter`` unpatched."""
        ...


@dataclass
class TrainingExample:
    """A fixed model input and detached target velocity on CPU."""

    prompt_id: str
    sigma: float
    state: torch.Tensor
    target: torch.Tensor


@dataclass
class TrainingBatch:
    """A collated fixed batch ready for adapter execution."""

    state: torch.Tensor
    target: torch.Tensor
    sigma: torch.Tensor
    encoding: PromptEncoding


def projections_for(adapter: FlowDiTAdapter, context: UnlearnContext) -> Dict[str, nn.Linear]:
    """Resolve the exact configured block/projection scope or raise an error."""
    return dict(resolve_projections(adapter, context.target_blocks, context.projection_names))


def make_training_examples(
    adapter: FlowDiTAdapter,
    context: UnlearnContext,
    prompt_ids: Sequence[str],
    retain: bool,
) -> List[TrainingExample]:
    """Precompute detached original-model targets before any patch is attached.

    Forget target: ``v_anchor - guidance * (v_forget - v_anchor)``.
    Retain target: the original conditional velocity, giving boundary regularization.
    """
    if not context.sigmas:
        raise ValueError("At least one training sigma is required")
    examples: List[TrainingExample] = []
    with torch.no_grad():
        for prompt_id in prompt_ids:
            sample = context.samples[prompt_id]
            encoding = context.encodings[prompt_id]
            for sigma_value in context.sigmas:
                sigma = torch.full((sample.x_0.shape[0],), float(sigma_value))
                state = adapter.flow_state(sample, sigma)
                sigma = sigma.to(state.device)
                conditional = adapter.predict_velocity(state, sigma, encoding)
                if retain:
                    target = conditional
                else:
                    anchor = adapter.predict_velocity(state, sigma, context.anchor_encoding)
                    guidance = context.config.negative_guidance
                    target = anchor - guidance * (conditional - anchor)
                examples.append(
                    TrainingExample(
                        prompt_id=prompt_id,
                        sigma=float(sigma_value),
                        state=state.detach().cpu(),
                        target=target.detach().cpu(),
                    )
                )
    return examples


def collate_examples(
    examples: Sequence[TrainingExample],
    encodings: Mapping[str, PromptEncoding],
    step: int,
    batch_size: int,
) -> TrainingBatch:
    """Collate a deterministic cyclic batch without replacing fixed initial latents."""
    if not examples:
        raise ValueError("Cannot collate an empty training-example list")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    start = (step * batch_size) % len(examples)
    indices = [(start + offset) % len(examples) for offset in range(batch_size)]
    selected = [examples[index] for index in indices]
    prompt_ids = [example.prompt_id for example in selected]
    return TrainingBatch(
        state=torch.cat([example.state for example in selected], dim=0),
        target=torch.cat([example.target for example in selected], dim=0),
        sigma=torch.tensor([example.sigma for example in selected], dtype=torch.float32),
        encoding=encoding_for(encodings, prompt_ids),
    )


def velocity_loss(adapter: FlowDiTAdapter, batch: TrainingBatch) -> torch.Tensor:
    """Compute float32 MSE against a detached target with identical tensor shapes."""
    prediction = adapter.predict_velocity(batch.state, batch.sigma, batch.encoding)
    target = batch.target.to(device=prediction.device, dtype=prediction.dtype)
    if prediction.shape != target.shape:
        raise ValueError(f"Velocity/target shape mismatch: {prediction.shape} vs {target.shape}")
    return F.mse_loss(prediction.float(), target.float())


@contextmanager
def frozen_transformer(adapter: FlowDiTAdapter) -> Iterator[None]:
    """Disable transformer parameter gradients and dropout during patch-factor training."""
    module = adapter.transformer
    parameters = list(module.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    training = module.training
    for parameter in parameters:
        parameter.requires_grad_(False)
    module.eval()
    try:
        yield
    finally:
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)
        module.train(training)


def _linear(adapter: FlowDiTAdapter, name: str) -> nn.Linear:
    module = adapter.get_submodule(name)
    if not isinstance(module, nn.Linear):
        raise TypeError(f"Patch target {name} is {type(module).__name__}, not nn.Linear")
    return module


def _validate_low_rank_shapes(
    module: nn.Linear, a: torch.Tensor, b: torch.Tensor, rank: Optional[int]
) -> None:
    expected_a = (rank, module.in_features)
    expected_b = (module.out_features, rank)
    if tuple(a.shape) != expected_a or tuple(b.shape) != expected_b:
        raise ValueError(
            f"Low-rank shape mismatch for {module}: A={a.shape}, B={b.shape}; "
            f"expected A={expected_a}, B={expected_b}"
        )


def _validate_dense_shape(module: nn.Linear, delta: torch.Tensor) -> None:
    if delta.shape != module.weight.shape:
        raise ValueError(f"Dense delta {delta.shape} != weight {module.weight.shape}")


def _low_rank_hook(a: torch.Tensor, b: torch.Tensor, scaling: float) -> object:
    def hook(
        module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        del module
        if not isinstance(output, torch.Tensor) or not inputs:
            raise TypeError("Low-rank patches require Linear tensor inputs and outputs")
        hidden = F.linear(inputs[0], a.to(device=inputs[0].device, dtype=inputs[0].dtype))
        update = F.linear(hidden, b.to(device=hidden.device, dtype=hidden.dtype))
        return output + scaling * update

    return hook


def _dense_hook(delta: torch.Tensor) -> object:
    def hook(
        module: nn.Module, inputs: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        del module
        if not isinstance(output, torch.Tensor) or not inputs:
            raise TypeError("Dense patches require Linear tensor inputs and outputs")
        update = F.linear(inputs[0], delta.to(device=inputs[0].device, dtype=inputs[0].dtype))
        return output + update

    return hook
