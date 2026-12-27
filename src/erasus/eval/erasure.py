"""Forget-concept erasure metrics with explicit surrogate and external scorers."""

from __future__ import annotations

import importlib
from typing import Dict, Mapping, Optional, Protocol, Sequence

import torch

from erasus.core.config import EvaluationConfig
from erasus.core.seed import resolve_device
from erasus.core.types import PromptEncoding, PromptItem, TrajectorySample
from erasus.models.base import FlowDiTAdapter


class ExternalConceptScorer(Protocol):
    """Plugin interface returning one concept score per image/prompt pair."""

    def score(self, images: Sequence[object], prompts: Sequence[str]) -> torch.Tensor:
        """Score paired images and prompts; higher means more concept presence."""
        ...


class ClipConceptScorer:
    """Optional CLIP image/text similarity scorer using a config-driven checkpoint."""

    def __init__(self, model_id: str, device: str = "cpu") -> None:
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as error:
            raise ImportError(f"CLIP scorer requires transformers: {error}") from error
        self.device = resolve_device(device)
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()

    def score(self, images: Sequence[object], prompts: Sequence[str]) -> torch.Tensor:
        """Return diagonal CLIP logits for equally sized image/prompt sequences."""
        if len(images) != len(prompts) or not images:
            raise ValueError("CLIP scoring needs equally sized, non-empty image/prompt lists")
        inputs = self.processor(
            text=list(prompts), images=list(images), return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits_per_image
        return logits.diagonal().detach().cpu().float()


def load_external_scorer(
    config: EvaluationConfig, model_device: str
) -> Optional[ExternalConceptScorer]:
    """Load the configured scorer or return ``None`` for the latent-gap surrogate."""
    if config.scorer == "velocity":
        return None
    if config.scorer == "clip":
        if not config.scorer_model_id:
            raise ValueError("evaluation.scorer_model_id is required for the CLIP scorer")
        return ClipConceptScorer(config.scorer_model_id, model_device)
    if config.scorer == "external":
        if not config.scorer_factory:
            raise ValueError("evaluation.scorer_factory must be 'module:attribute'")
        module_name, separator, attribute = config.scorer_factory.partition(":")
        if not separator or not module_name or not attribute:
            raise ValueError("evaluation.scorer_factory must be 'module:attribute'")
        factory = getattr(importlib.import_module(module_name), attribute)
        scorer = factory()
        if not hasattr(scorer, "score"):
            raise TypeError("External scorer factory must return an object with score()")
        return scorer
    raise ValueError(f"Unknown evaluation scorer: {config.scorer}")


def generation_concept_gap(
    adapter: FlowDiTAdapter,
    encoding: PromptEncoding,
    anchor_encoding: PromptEncoding,
    initial_noise: torch.Tensor,
    num_inference_steps: int,
    guidance_scale: float,
) -> torch.Tensor:
    """Return per-item RMS latent separation from the anchor generation.

    This is a geometry surrogate, not a classifier-based erasure rate. Both generations
    use exactly the same initial noise, step count, and guidance scale.
    """
    concept = adapter.generate_latents(encoding, initial_noise, num_inference_steps, guidance_scale)
    anchor = adapter.generate_latents(
        anchor_encoding, initial_noise, num_inference_steps, guidance_scale
    )
    if concept.shape != anchor.shape:
        raise ValueError(f"Concept/anchor latent mismatch: {concept.shape} vs {anchor.shape}")
    difference = (concept - anchor).reshape(concept.shape[0], -1).float()
    return difference.pow(2).mean(dim=1).sqrt()


def measure_generation_gaps(
    adapter: FlowDiTAdapter,
    samples: Mapping[str, TrajectorySample],
    encodings: Mapping[str, PromptEncoding],
    prompt_ids: Sequence[str],
    anchor_encoding: PromptEncoding,
    num_inference_steps: int,
    guidance_scale: float,
) -> Dict[str, float]:
    """Measure one fixed-noise latent concept gap per prompt ID."""
    gaps: Dict[str, float] = {}
    for prompt_id in prompt_ids:
        gap = generation_concept_gap(
            adapter,
            encodings[prompt_id],
            anchor_encoding,
            samples[prompt_id].x_0,
            num_inference_steps,
            guidance_scale,
        )
        if gap.numel() != 1:
            raise ValueError("Per-prompt gap measurement requires a batch of one")
        gaps[prompt_id] = float(gap.item())
    return gaps


def measure_external_scores(
    adapter: FlowDiTAdapter,
    samples: Mapping[str, TrajectorySample],
    encodings: Mapping[str, PromptEncoding],
    prompts: Sequence[PromptItem],
    scorer: ExternalConceptScorer,
    num_inference_steps: int,
    guidance_scale: float,
) -> Dict[str, float]:
    """Score decoded generations with a pluggable CLIP/VLM/external scorer."""
    scores: Dict[str, float] = {}
    for prompt in prompts:
        latents = adapter.generate_latents(
            encodings[prompt.id],
            samples[prompt.id].x_0,
            num_inference_steps,
            guidance_scale,
        )
        images = adapter.decode_latents(latents)
        if len(images) != 1:
            raise ValueError("External per-prompt scoring requires one decoded image")
        value = scorer.score(images, [prompt.text])
        if value.numel() != 1:
            raise ValueError("External scorer must return one value per image/prompt pair")
        scores[prompt.id] = float(value.reshape(-1)[0].item())
    return scores


def erasure_summary(
    original: Mapping[str, float],
    patched: Mapping[str, float],
    metric_name: str,
    signed: bool = False,
) -> Dict[str, object]:
    """Compare original/patched concept presence without clamping negative outcomes.

    Non-negative gaps (the latent surrogate) keep the remaining-ratio/erasure-rate
    view. Signed scores such as CLIP logits report the paired difference
    ``original - patched`` instead: a ratio against ``abs(original)`` would read an
    unchanged negative score as more than 100% erasure.
    """
    if set(original) != set(patched) or not original:
        raise ValueError("Original and patched score IDs must match and be non-empty")
    epsilon = 1e-12
    per_prompt: Dict[str, Dict[str, float]] = {}
    for prompt_id in sorted(original):
        if signed:
            per_prompt[prompt_id] = {
                "original": float(original[prompt_id]),
                "patched": float(patched[prompt_id]),
                "score_drop": float(original[prompt_id] - patched[prompt_id]),
            }
        else:
            ratio = patched[prompt_id] / (abs(original[prompt_id]) + epsilon)
            per_prompt[prompt_id] = {
                "original": float(original[prompt_id]),
                "patched": float(patched[prompt_id]),
                "remaining_ratio": float(ratio),
                "erasure_rate": float(1.0 - ratio),
            }
    count = len(per_prompt)
    summary: Dict[str, object] = {
        "metric": metric_name,
        "per_prompt": per_prompt,
        "clamped": False,
    }
    if signed:
        summary["direction"] = "higher score_drop indicates more suppression"
        summary["mean_score_drop"] = (
            sum(value["score_drop"] for value in per_prompt.values()) / count
        )
    else:
        summary["direction"] = (
            "lower remaining_ratio and higher erasure_rate indicate more suppression"
        )
        summary["mean_remaining_ratio"] = (
            sum(value["remaining_ratio"] for value in per_prompt.values()) / count
        )
        summary["mean_erasure_rate"] = (
            sum(value["erasure_rate"] for value in per_prompt.values()) / count
        )
        summary["denominator_epsilon"] = epsilon
    return summary
