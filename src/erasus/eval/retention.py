"""Collateral-drift metrics for hard-neighbour and unrelated retain prompts."""

from __future__ import annotations

import importlib
from typing import Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F

from erasus.core.types import PromptEncoding, TrajectorySample
from erasus.models.base import FlowDiTAdapter

VelocityCapture = Dict[str, List[Tuple[float, torch.Tensor]]]


def capture_velocities(
    adapter: FlowDiTAdapter,
    samples: Mapping[str, TrajectorySample],
    encodings: Mapping[str, PromptEncoding],
    prompt_ids: Sequence[str],
    sigmas: Sequence[float],
) -> VelocityCapture:
    """Capture original velocities on CPU for exact before/after drift comparisons."""
    capture: VelocityCapture = {prompt_id: [] for prompt_id in prompt_ids}
    with torch.no_grad():
        for prompt_id in prompt_ids:
            sample = samples[prompt_id]
            for sigma_value in sigmas:
                sigma = torch.full((sample.x_0.shape[0],), float(sigma_value))
                state = adapter.flow_state(sample, sigma)
                velocity = adapter.predict_velocity(
                    state, sigma.to(state.device), encodings[prompt_id]
                )
                capture[prompt_id].append((float(sigma_value), velocity.detach().cpu()))
    return capture


def measure_velocity_drift(
    adapter: FlowDiTAdapter,
    samples: Mapping[str, TrajectorySample],
    encodings: Mapping[str, PromptEncoding],
    capture: VelocityCapture,
) -> Dict[str, Dict[str, float]]:
    """Measure current-vs-captured relative MSE and cosine similarity per prompt."""
    results: Dict[str, Dict[str, float]] = {}
    with torch.no_grad():
        for prompt_id, references in capture.items():
            relative_mses: List[float] = []
            cosines: List[float] = []
            for sigma_value, original in references:
                sample = samples[prompt_id]
                sigma = torch.full((sample.x_0.shape[0],), sigma_value)
                state = adapter.flow_state(sample, sigma)
                current = (
                    adapter.predict_velocity(state, sigma.to(state.device), encodings[prompt_id])
                    .detach()
                    .cpu()
                )
                original_flat = original.reshape(original.shape[0], -1).float()
                current_flat = current.reshape(current.shape[0], -1).float()
                numerator = (current_flat - original_flat).pow(2).sum(dim=1)
                denominator = original_flat.pow(2).sum(dim=1).clamp_min(1e-12)
                relative_mses.extend((numerator / denominator).tolist())
                cosines.extend(F.cosine_similarity(current_flat, original_flat, dim=1).tolist())
            results[prompt_id] = {
                "relative_velocity_mse": sum(relative_mses) / len(relative_mses),
                "velocity_cosine_similarity": sum(cosines) / len(cosines),
            }
    return results


def retention_summary(groups: Mapping[str, Mapping[str, Mapping[str, float]]]) -> Dict[str, object]:
    """Aggregate drift independently for hard-neighbour and unrelated retain groups."""
    summary: Dict[str, object] = {
        "metric": "relative_velocity_drift_surrogate",
        "direction": (
            "lower relative_velocity_mse and higher cosine_similarity indicate better retention"
        ),
        "groups": {},
    }
    group_metrics: Dict[str, object] = summary["groups"]
    for group_name, prompts in groups.items():
        values = list(prompts.values())
        group_metrics[group_name] = {
            "prompt_count": len(values),
            "mean_relative_velocity_mse": (
                sum(value["relative_velocity_mse"] for value in values) / len(values)
                if values
                else None
            ),
            "mean_velocity_cosine_similarity": (
                sum(value["velocity_cosine_similarity"] for value in values) / len(values)
                if values
                else None
            ),
            "per_prompt": prompts,
        }
    return summary


class LpipsStructureScorer:
    """Optional LPIPS structure/perceptual drift hook for real decoded images."""

    def __init__(self, device: str = "cpu") -> None:
        try:
            import lpips
        except ImportError as error:
            raise ImportError(f"LPIPS structure scoring requires lpips: {error}") from error
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net="vgg").to(self.device).eval()

    def compare(self, before: object, after: object) -> float:
        """Return LPIPS distance between two PIL images."""
        import numpy as np
        from PIL import Image

        if not isinstance(before, Image.Image) or not isinstance(after, Image.Image):
            raise TypeError("LPIPS comparison requires two PIL images")
        tensors = []
        for image in (before, after):
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
            tensors.append(tensor.to(self.device) * 2.0 - 1.0)
        with torch.no_grad():
            value = self.model(tensors[0], tensors[1])
        return float(value.detach().cpu().item())


def load_structure_hook(factory: str) -> object:
    """Load a custom ``module:attribute`` structure/layout comparison hook."""
    module_name, separator, attribute = factory.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("structure_hook must be 'lpips' or 'module:attribute'")
    return getattr(importlib.import_module(module_name), attribute)
