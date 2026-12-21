"""Shared, serializable types for prompt-driven flow-matching experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import torch
import yaml


@dataclass(frozen=True)
class PromptItem:
    """A stable prompt identifier and its text.

    IDs, rather than list positions alone, are written to artifacts so coresets remain
    auditable when a prompt file is reordered.
    """

    id: str
    text: str
    group: str


@dataclass
class PromptPool:
    """Structured forget, retain, and adversarial prompt splits."""

    forget: List[PromptItem] = field(default_factory=list)
    hard_neighbour_retain: List[PromptItem] = field(default_factory=list)
    unrelated_retain: List[PromptItem] = field(default_factory=list)
    adversarial_paraphrase: List[PromptItem] = field(default_factory=list)

    def __post_init__(self) -> None:
        items = list(self.all_prompts())
        ids = [item.id for item in items]
        if len(ids) != len(set(ids)):
            raise ValueError("Prompt IDs must be unique across all splits")
        if not self.forget:
            raise ValueError("PromptPool requires at least one forget prompt")

    def all_prompts(self) -> Iterator[PromptItem]:
        """Iterate over every split in a stable order."""
        for group in (
            self.forget,
            self.hard_neighbour_retain,
            self.unrelated_retain,
            self.adversarial_paraphrase,
        ):
            yield from group

    def group(self, name: str) -> List[PromptItem]:
        """Return a split by its YAML field name."""
        if name not in {
            "forget",
            "hard_neighbour_retain",
            "unrelated_retain",
            "adversarial_paraphrase",
        }:
            raise KeyError(f"Unknown prompt group: {name}")
        return list(getattr(self, name))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PromptPool":
        """Load string or ``{id, prompt}`` entries from each prompt split."""
        with Path(path).open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        unknown = set(raw) - {
            "forget",
            "hard_neighbour_retain",
            "unrelated_retain",
            "adversarial_paraphrase",
        }
        if unknown:
            raise ValueError(f"Unknown prompt-set fields: {sorted(unknown)}")
        splits: Dict[str, List[PromptItem]] = {}
        for group in (
            "forget",
            "hard_neighbour_retain",
            "unrelated_retain",
            "adversarial_paraphrase",
        ):
            entries = raw.get(group, []) or []
            items: List[PromptItem] = []
            for index, entry in enumerate(entries):
                if isinstance(entry, str):
                    item_id, text = f"{group}_{index:03d}", entry
                elif isinstance(entry, Mapping):
                    if set(entry) != {"id", "prompt"}:
                        raise ValueError(f"{group}[{index}] must contain exactly 'id' and 'prompt'")
                    item_id, text = str(entry["id"]), str(entry["prompt"])
                else:
                    raise TypeError(f"{group}[{index}] must be a string or mapping")
                if not item_id or not text:
                    raise ValueError(f"{group}[{index}] has an empty ID or prompt")
                items.append(PromptItem(id=item_id, text=text, group=group))
            splits[group] = items
        return cls(**splits)


@dataclass
class PromptEncoding:
    """Cached text-encoder outputs, always stored on CPU between model calls.

    ``embeddings`` has shape ``[B, D]`` for the toy model or ``[B, S, D]`` for a
    transformer text encoder. Pooled and negative embeddings are model-family specific.
    """

    embeddings: torch.Tensor
    pooled: Optional[torch.Tensor] = None
    negative_embeddings: Optional[torch.Tensor] = None
    negative_pooled: Optional[torch.Tensor] = None

    def to(self, device: torch.device | str) -> "PromptEncoding":
        """Move all populated tensors to ``device``."""
        return PromptEncoding(
            embeddings=self.embeddings.to(device),
            pooled=self.pooled.to(device) if self.pooled is not None else None,
            negative_embeddings=(
                self.negative_embeddings.to(device)
                if self.negative_embeddings is not None
                else None
            ),
            negative_pooled=(
                self.negative_pooled.to(device) if self.negative_pooled is not None else None
            ),
        )

    def cpu(self) -> "PromptEncoding":
        """Return a CPU copy suitable for disk or host-RAM caching."""
        return PromptEncoding(
            embeddings=self.embeddings.detach().cpu(),
            pooled=self.pooled.detach().cpu() if self.pooled is not None else None,
            negative_embeddings=(
                self.negative_embeddings.detach().cpu()
                if self.negative_embeddings is not None
                else None
            ),
            negative_pooled=(
                self.negative_pooled.detach().cpu() if self.negative_pooled is not None else None
            ),
        )


@dataclass
class TrajectorySample:
    """One fixed rectified-flow training trajectory.

    ``x_0`` is initial noise and ``x_1`` is a clean/reference latent. Both tensors have
    identical model-ready shapes. Sigma zero denotes clean data and sigma one denotes noise.
    """

    prompt_id: str
    x_0: torch.Tensor
    x_1: torch.Tensor


@dataclass
class CoresetSelection:
    """Selected candidate positions, stable prompt IDs, scores, and selector metadata."""

    indices: List[int]
    prompt_ids: List[str]
    scores: List[float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SensitivityProfile:
    """Block and sigma-window sensitivity scores for forget-concept suppression."""

    block_scores: Dict[str, float]
    timestep_scores: Dict[str, float]
    selected_blocks: List[str]
    timestep_window: Tuple[float, float]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CheckResult:
    """One explicitly completed, skipped, or failed audit check."""

    name: str
    status: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvalReport:
    """Deterministic metrics and audit statuses written by an experiment run."""

    metrics: Dict[str, Any] = field(default_factory=dict)
    checks: List[CheckResult] = field(default_factory=list)
    artifacts: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metrics": self.metrics,
            "checks": [check.to_dict() for check in self.checks],
            "artifacts": dict(sorted(self.artifacts.items())),
        }


def encoding_for(
    encodings: Mapping[str, PromptEncoding], prompt_ids: Sequence[str]
) -> PromptEncoding:
    """Concatenate per-prompt encodings in the requested order."""
    selected = [encodings[prompt_id] for prompt_id in prompt_ids]
    if not selected:
        raise ValueError("At least one prompt encoding is required")

    def join(attribute: str) -> Optional[torch.Tensor]:
        tensors = [getattr(encoding, attribute) for encoding in selected]
        if all(tensor is None for tensor in tensors):
            return None
        if any(tensor is None for tensor in tensors):
            raise ValueError(f"Partial {attribute} embeddings are not supported")
        return torch.cat(tensors, dim=0)

    return PromptEncoding(
        embeddings=join("embeddings"),
        pooled=join("pooled"),
        negative_embeddings=join("negative_embeddings"),
        negative_pooled=join("negative_pooled"),
    )
