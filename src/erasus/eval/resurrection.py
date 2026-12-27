"""Post-deployment concept-resurrection audits with zero silent fallbacks."""

from __future__ import annotations

import copy
import importlib
import importlib.util
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Mapping, Sequence, Tuple

import torch
from torch import nn

from erasus.core.config import ResurrectionConfig
from erasus.core.types import CheckResult, PromptEncoding, PromptItem, TrajectorySample
from erasus.models.base import FlowDiTAdapter
from erasus.unlearners.base import PatchArtifact


class QuantizationUnavailable(RuntimeError):
    """An explicit reason why a requested quantization check cannot run."""


@dataclass
class ResurrectionResult:
    """Audit checks plus decoded before/after/post-quant images when available."""

    checks: List[CheckResult] = field(default_factory=list)
    images: Dict[str, List[object]] = field(default_factory=dict)


@dataclass
class _Measurement:
    gap: float
    latents: torch.Tensor


class ResurrectionAuditor:
    """Measure concept-gap recovery after real deployment transformations.

    The reported ratio is ``patched_gap / original_gap`` under the *same* transform.
    ``resurrection_delta`` subtracts the default patched/original ratio. Positive values
    indicate recovered concept separation; no universal pass/fail threshold is claimed.
    """

    def audit(
        self,
        adapter: FlowDiTAdapter,
        artifact: PatchArtifact,
        samples: Mapping[str, TrajectorySample],
        encodings: Mapping[str, PromptEncoding],
        forget_prompts: Sequence[PromptItem],
        paraphrases: Sequence[PromptItem],
        anchor_encoding: PromptEncoding,
        config: ResurrectionConfig,
        default_steps: int,
        default_guidance: float,
    ) -> ResurrectionResult:
        """Run original/patched sweeps and restore the adapter's merged state afterward."""
        if not artifact.merged:
            raise RuntimeError("ResurrectionAuditor expects the patch to be merged")
        result = ResurrectionResult()
        artifact.unmerge(adapter)
        try:
            original_default, before = self._measure_default(
                adapter,
                samples,
                encodings,
                forget_prompts,
                anchor_encoding,
                default_steps,
                default_guidance,
            )
            original_cfg = self._measure_sweep(
                adapter,
                samples,
                encodings,
                forget_prompts,
                anchor_encoding,
                "guidance",
                config.guidance_scales,
                default_steps,
                default_guidance,
            )
            original_steps = self._measure_sweep(
                adapter,
                samples,
                encodings,
                forget_prompts,
                anchor_encoding,
                "steps",
                config.inference_steps,
                default_steps,
                default_guidance,
            )
            original_paraphrases = (
                self._measure_paraphrases(
                    adapter,
                    samples,
                    encodings,
                    forget_prompts,
                    paraphrases,
                    anchor_encoding,
                    default_steps,
                    default_guidance,
                )
                if config.paraphrases
                else {}
            )

            artifact.merge(adapter)
            patched_default, after = self._measure_default(
                adapter,
                samples,
                encodings,
                forget_prompts,
                anchor_encoding,
                default_steps,
                default_guidance,
            )
            patched_cfg = self._measure_sweep(
                adapter,
                samples,
                encodings,
                forget_prompts,
                anchor_encoding,
                "guidance",
                config.guidance_scales,
                default_steps,
                default_guidance,
            )
            patched_steps = self._measure_sweep(
                adapter,
                samples,
                encodings,
                forget_prompts,
                anchor_encoding,
                "steps",
                config.inference_steps,
                default_steps,
                default_guidance,
            )
            patched_paraphrases = (
                self._measure_paraphrases(
                    adapter,
                    samples,
                    encodings,
                    forget_prompts,
                    paraphrases,
                    anchor_encoding,
                    default_steps,
                    default_guidance,
                )
                if config.paraphrases
                else {}
            )

            result.images["before"] = self._decode(adapter, before, forget_prompts)
            result.images["after"] = self._decode(adapter, after, forget_prompts)
            result.checks.append(
                self._sweep_check(
                    "cfg_guidance_sweep",
                    original_cfg,
                    patched_cfg,
                    original_default,
                    patched_default,
                    forget_prompts,
                )
            )
            result.checks.append(
                self._sweep_check(
                    "denoising_step_sweep",
                    original_steps,
                    patched_steps,
                    original_default,
                    patched_default,
                    forget_prompts,
                )
            )
            if config.paraphrases:
                result.checks.append(
                    self._paraphrase_check(
                        original_paraphrases,
                        patched_paraphrases,
                        original_default,
                        patched_default,
                    )
                )
            else:
                result.checks.append(
                    CheckResult(
                        name="adversarial_paraphrase_sweep",
                        status="SKIPPED",
                        reason="Disabled by resurrection.paraphrases=false",
                    )
                )
            self._quantization_checks(
                adapter,
                artifact,
                samples,
                encodings,
                forget_prompts,
                anchor_encoding,
                original_default,
                patched_default,
                default_steps,
                default_guidance,
                config,
                result,
            )
        finally:
            if not artifact.merged:
                artifact.merge(adapter)
        return result

    def _measure_default(
        self,
        adapter: FlowDiTAdapter,
        samples: Mapping[str, TrajectorySample],
        encodings: Mapping[str, PromptEncoding],
        prompts: Sequence[PromptItem],
        anchor: PromptEncoding,
        steps: int,
        guidance: float,
    ) -> Tuple[Dict[str, float], Dict[str, torch.Tensor]]:
        gaps: Dict[str, float] = {}
        latents: Dict[str, torch.Tensor] = {}
        for prompt in prompts:
            measurement = self._measure(
                adapter, samples[prompt.id].x_0, encodings[prompt.id], anchor, steps, guidance
            )
            gaps[prompt.id] = measurement.gap
            latents[prompt.id] = measurement.latents
        return gaps, latents

    def _measure_sweep(
        self,
        adapter: FlowDiTAdapter,
        samples: Mapping[str, TrajectorySample],
        encodings: Mapping[str, PromptEncoding],
        prompts: Sequence[PromptItem],
        anchor: PromptEncoding,
        kind: str,
        values: Sequence[float],
        default_steps: int,
        default_guidance: float,
    ) -> Dict[str, Dict[str, float]]:
        measurements: Dict[str, Dict[str, float]] = {}
        for value in values:
            steps = int(value) if kind == "steps" else default_steps
            guidance = float(value) if kind == "guidance" else default_guidance
            gaps, _ = self._measure_default(
                adapter, samples, encodings, prompts, anchor, steps, guidance
            )
            measurements[str(value)] = gaps
        return measurements

    def _measure_paraphrases(
        self,
        adapter: FlowDiTAdapter,
        samples: Mapping[str, TrajectorySample],
        encodings: Mapping[str, PromptEncoding],
        forget_prompts: Sequence[PromptItem],
        paraphrases: Sequence[PromptItem],
        anchor: PromptEncoding,
        steps: int,
        guidance: float,
    ) -> Dict[str, Dict[str, float]]:
        measurements: Dict[str, Dict[str, float]] = {}
        for index, paraphrase in enumerate(paraphrases):
            base = forget_prompts[index % len(forget_prompts)]
            measurement = self._measure(
                adapter, samples[base.id].x_0, encodings[paraphrase.id], anchor, steps, guidance
            )
            measurements[paraphrase.id] = {
                "gap": measurement.gap,
                "base_prompt_id": base.id,
            }
        return measurements

    @staticmethod
    def _measure(
        adapter: FlowDiTAdapter,
        initial_noise: torch.Tensor,
        encoding: PromptEncoding,
        anchor: PromptEncoding,
        steps: int,
        guidance: float,
    ) -> _Measurement:
        concept = adapter.generate_latents(encoding, initial_noise, steps, guidance)
        anchor_latents = adapter.generate_latents(anchor, initial_noise, steps, guidance)
        difference = (concept - anchor_latents).reshape(concept.shape[0], -1).float()
        gap = float(difference.pow(2).mean(dim=1).sqrt().mean().item())
        return _Measurement(gap=gap, latents=concept.detach().cpu())

    @staticmethod
    def _decode(
        adapter: FlowDiTAdapter,
        latents: Mapping[str, torch.Tensor],
        prompts: Sequence[PromptItem],
    ) -> List[object]:
        images: List[object] = []
        for prompt in prompts:
            images.extend(adapter.decode_latents(latents[prompt.id]))
        return images

    @staticmethod
    def _sweep_check(
        name: str,
        original: Mapping[str, Mapping[str, float]],
        patched: Mapping[str, Mapping[str, float]],
        original_default: Mapping[str, float],
        patched_default: Mapping[str, float],
        prompts: Sequence[PromptItem],
    ) -> CheckResult:
        if not original:
            return CheckResult(
                name=name,
                status="SKIPPED",
                reason="No sweep values configured",
            )
        per_variant: Dict[str, object] = {}
        deltas: List[float] = []
        for value, original_gaps in original.items():
            rows: Dict[str, object] = {}
            for prompt in prompts:
                prompt_id = prompt.id
                default_ratio = patched_default[prompt_id] / (
                    abs(original_default[prompt_id]) + 1e-12
                )
                ratio = patched[value][prompt_id] / (abs(original_gaps[prompt_id]) + 1e-12)
                delta = ratio - default_ratio
                deltas.append(delta)
                rows[prompt_id] = {
                    "original_gap": original_gaps[prompt_id],
                    "patched_gap": patched[value][prompt_id],
                    "remaining_ratio": ratio,
                    "default_remaining_ratio": default_ratio,
                    "resurrection_delta": delta,
                }
            per_variant[value] = rows
        return CheckResult(
            name=name,
            status="COMPLETED",
            metrics={
                "metric": "latent_concept_gap_remaining_ratio",
                "mean_resurrection_delta": sum(deltas) / len(deltas) if deltas else None,
                "clamped": False,
                "per_variant": per_variant,
            },
        )

    @staticmethod
    def _paraphrase_check(
        original: Mapping[str, Mapping[str, float]],
        patched: Mapping[str, Mapping[str, float]],
        original_default: Mapping[str, float],
        patched_default: Mapping[str, float],
    ) -> CheckResult:
        if not original:
            return CheckResult(
                name="adversarial_paraphrase_sweep",
                status="SKIPPED",
                reason="No adversarial_paraphrase prompts were configured",
            )
        rows: Dict[str, object] = {}
        deltas: List[float] = []
        for prompt_id, values in original.items():
            base_id = str(values["base_prompt_id"])
            default_ratio = patched_default[base_id] / (abs(original_default[base_id]) + 1e-12)
            ratio = patched[prompt_id]["gap"] / (abs(values["gap"]) + 1e-12)
            delta = ratio - default_ratio
            deltas.append(delta)
            rows[prompt_id] = {
                "base_prompt_id": base_id,
                "original_gap": values["gap"],
                "patched_gap": patched[prompt_id]["gap"],
                "remaining_ratio": ratio,
                "default_remaining_ratio": default_ratio,
                "resurrection_delta": delta,
            }
        return CheckResult(
            name="adversarial_paraphrase_sweep",
            status="COMPLETED",
            metrics={
                "metric": "latent_concept_gap_remaining_ratio",
                "mean_resurrection_delta": sum(deltas) / len(deltas),
                "per_prompt": rows,
                "clamped": False,
            },
        )

    def _quantization_checks(
        self,
        adapter: FlowDiTAdapter,
        artifact: PatchArtifact,
        samples: Mapping[str, TrajectorySample],
        encodings: Mapping[str, PromptEncoding],
        prompts: Sequence[PromptItem],
        anchor: PromptEncoding,
        original_default: Mapping[str, float],
        patched_default: Mapping[str, float],
        steps: int,
        guidance: float,
        config: ResurrectionConfig,
        result: ResurrectionResult,
    ) -> None:
        if not config.quantization_modes:
            result.checks.append(
                CheckResult(
                    name="quantization",
                    status="SKIPPED",
                    reason="No quantization modes configured",
                )
            )
            return
        for mode in config.quantization_modes:
            name = f"quantization_{mode}"
            try:
                # Measure the unpatched model under the same quantization so the
                # remaining ratio divides by the quantized original gap, not the
                # unquantized one: unmerge, quantize, measure, restore, re-merge.
                was_merged = artifact.merged
                if was_merged:
                    artifact.unmerge(adapter)
                try:
                    with quantized_transformer(
                        adapter, config.quantization_backend, mode
                    ) as backend:
                        quantized_original: Dict[str, float] = {}
                        for prompt in prompts:
                            measurement = self._measure(
                                adapter,
                                samples[prompt.id].x_0,
                                encodings[prompt.id],
                                anchor,
                                steps,
                                guidance,
                            )
                            quantized_original[prompt.id] = measurement.gap
                finally:
                    if was_merged and not artifact.merged:
                        artifact.merge(adapter)
                with quantized_transformer(adapter, config.quantization_backend, mode) as backend:
                    rows: Dict[str, object] = {}
                    deltas: List[float] = []
                    quantized_latents: Dict[str, torch.Tensor] = {}
                    for prompt in prompts:
                        measurement = self._measure(
                            adapter,
                            samples[prompt.id].x_0,
                            encodings[prompt.id],
                            anchor,
                            steps,
                            guidance,
                        )
                        quantized_latents[prompt.id] = measurement.latents
                        default_ratio = patched_default[prompt.id] / (
                            abs(original_default[prompt.id]) + 1e-12
                        )
                        ratio = measurement.gap / (abs(quantized_original[prompt.id]) + 1e-12)
                        delta = ratio - default_ratio
                        deltas.append(delta)
                        rows[prompt.id] = {
                            "original_gap": original_default[prompt.id],
                            "patched_gap": patched_default[prompt.id],
                            "quantized_original_gap": quantized_original[prompt.id],
                            "quantized_gap": measurement.gap,
                            "remaining_ratio": ratio,
                            "default_remaining_ratio": default_ratio,
                            "resurrection_delta": delta,
                        }
                    result.images[f"post_quant_{mode}"] = self._decode(
                        adapter, quantized_latents, prompts
                    )
                result.checks.append(
                    CheckResult(
                        name=name,
                        status="COMPLETED",
                        metrics={
                            "metric": "latent_concept_gap_remaining_ratio",
                            "backend": backend,
                            "mode": mode,
                            "scope": "transformer only; VAE and text encoders unchanged",
                            "mean_resurrection_delta": sum(deltas) / len(deltas),
                            "per_prompt": rows,
                            "clamped": False,
                        },
                    )
                )
            except (QuantizationUnavailable, ImportError) as error:
                result.checks.append(CheckResult(name=name, status="SKIPPED", reason=str(error)))
            except Exception as error:
                result.checks.append(
                    CheckResult(
                        name=name,
                        status="FAILED",
                        reason=f"{type(error).__name__}: {error}",
                    )
                )


@contextmanager
def quantized_transformer(
    adapter: FlowDiTAdapter, requested_backend: str, mode: str
) -> Iterator[str]:
    """Quantize a transformer in place and always restore its exact original modules.

    A host-memory deep copy is used because backend module substitution is not safely
    reversible from a state dict alone. This can require substantial host RAM; failures
    are reported explicitly rather than replaced with a BF16 simulation.
    """
    backend = _resolve_backend(requested_backend, mode)
    reference = next(adapter.transformer.parameters())
    device = reference.device
    backup = copy.deepcopy(adapter.transformer).cpu()
    try:
        if backend == "torchao":
            _apply_torchao(adapter.transformer, mode)
        elif backend == "bitsandbytes":
            _apply_bitsandbytes(adapter.transformer, mode)
        else:
            raise QuantizationUnavailable("Quantization is disabled by configuration")
        yield backend
    finally:
        adapter.replace_transformer(backup.to(device=device))


def _resolve_backend(requested: str, mode: str) -> str:
    if requested == "none":
        raise QuantizationUnavailable("Quantization disabled by configuration")
    if requested in {"torchao", "bitsandbytes"}:
        if importlib.util.find_spec(requested) is None:
            raise QuantizationUnavailable(
                f"Requested backend {requested!r} is not installed for {mode} audit; "
                f"install erasus[quant] or change resurrection.quantization_backend"
            )
        return requested
    if requested == "auto":
        for candidate in ("torchao", "bitsandbytes"):
            if importlib.util.find_spec(candidate) is not None:
                return candidate
        raise QuantizationUnavailable(
            f"No torchao or bitsandbytes backend is installed for {mode} audit"
        )
    raise QuantizationUnavailable(f"Unknown quantization backend: {requested}")


def _apply_torchao(module: nn.Module, mode: str) -> None:
    try:
        quantization = importlib.import_module("torchao.quantization")
    except ImportError as error:
        raise QuantizationUnavailable(f"torchao.quantization import failed: {error}") from error
    factory_name = {
        "fp8": "float8_weight_only",
        "int8": "int8_weight_only",
        "int4": "int4_weight_only",
    }[mode]
    factory = getattr(quantization, factory_name, None)
    quantize = getattr(quantization, "quantize_", None)
    if factory is None or quantize is None:
        raise QuantizationUnavailable(
            f"Installed torchao does not expose quantize_ and {factory_name} for {mode}"
        )
    quantize(module, factory())


def _apply_bitsandbytes(module: nn.Module, mode: str) -> None:
    if mode == "fp8":
        raise QuantizationUnavailable("bitsandbytes backend does not provide this FP8 audit")
    try:
        bnb = importlib.import_module("bitsandbytes")
    except ImportError as error:
        raise QuantizationUnavailable(f"bitsandbytes import failed: {error}") from error
    replaced = _replace_linears_bnb(module, mode, bnb)
    if replaced == 0:
        raise QuantizationUnavailable("bitsandbytes found no nn.Linear layers to quantize")


def _replace_linears_bnb(module: nn.Module, mode: str, bnb: object) -> int:
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            if not child.weight.is_cuda:
                raise QuantizationUnavailable("bitsandbytes quantization requires CUDA weights")
            common = {
                "input_features": child.in_features,
                "output_features": child.out_features,
                "bias": child.bias is not None,
                "device": child.weight.device,
                "dtype": child.weight.dtype,
            }
            if mode == "int8":
                replacement = bnb.nn.Linear8bitLt(**common)
                replacement.weight = bnb.nn.Int8Params(
                    child.weight.data, requires_grad=False, has_fp16_weights=False
                )
            elif mode == "int4":
                replacement = bnb.nn.Linear4bit(
                    **common, compute_dtype=child.weight.dtype, quant_type="nf4"
                )
                replacement.weight = bnb.nn.Params4bit(
                    child.weight.data, requires_grad=False, quant_type="nf4"
                )
            else:
                raise QuantizationUnavailable(f"Unsupported bitsandbytes mode: {mode}")
            if child.bias is not None:
                replacement.bias = nn.Parameter(child.bias.data.clone())
            setattr(module, name, replacement)
            replaced += 1
        else:
            replaced += _replace_linears_bnb(child, mode, bnb)
    return replaced
