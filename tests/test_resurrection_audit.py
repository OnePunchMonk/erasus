"""Honest resurrection statuses and deployment-transform restoration tests."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from erasus.eval.resurrection import (
    QuantizationUnavailable,
    ResurrectionAuditor,
    quantized_transformer,
)
from erasus.unlearners import SurgicalLoRA
from tests.test_surgical_lora_merge import _assert_state_equal, _context, _state


def test_missing_quant_backend_is_explicitly_skipped(prepared, config_factory, monkeypatch) -> None:
    config = config_factory()
    artifact = SurgicalLoRA().unlearn(prepared.adapter, _context(prepared, config))
    artifact.merge(prepared.adapter)
    real_find_spec = importlib.util.find_spec

    def missing(name: str, *args, **kwargs):
        if name == "torchao":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", missing)
    result = ResurrectionAuditor().audit(
        prepared.adapter,
        artifact,
        prepared.samples,
        prepared.encodings,
        prepared.pool.forget,
        prepared.pool.adversarial_paraphrase,
        prepared.anchor_encoding,
        config.resurrection,
        config.evaluation.inference_steps,
        config.evaluation.guidance_scale,
    )
    statuses = {check.name: check for check in result.checks}
    assert statuses["cfg_guidance_sweep"].status == "COMPLETED"
    assert statuses["denoising_step_sweep"].status == "COMPLETED"
    assert statuses["adversarial_paraphrase_sweep"].status == "COMPLETED"
    quant = statuses["quantization_int8"]
    assert quant.status == "SKIPPED"
    assert "torchao" in (quant.reason or "")
    assert "not installed" in (quant.reason or "")
    assert "backend" not in quant.metrics
    artifact.unmerge(prepared.adapter)


def test_quantization_context_restores_original_modules(monkeypatch, prepared) -> None:
    prepared.adapter.transformer.register_buffer(
        "float64_buffer", torch.ones(1, dtype=torch.float64)
    )
    original = _state(prepared.adapter)
    monkeypatch.setattr(
        "erasus.eval.resurrection._resolve_backend", lambda requested, mode: "torchao"
    )

    def fake_transform(module, mode: str) -> None:
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(0.01)

    monkeypatch.setattr("erasus.eval.resurrection._apply_torchao", fake_transform)
    with quantized_transformer(prepared.adapter, "torchao", "int8"):
        pass
    current = _state(prepared.adapter)
    for name in original:
        assert torch.equal(current[name], original[name]), name
    assert current["float64_buffer"].dtype == torch.float64


def test_disabled_sweeps_are_explicitly_skipped(prepared, config_factory) -> None:
    config = config_factory(
        resurrection={
            "paraphrases": False,
            "guidance_scales": [],
            "inference_steps": [],
            "quantization_modes": [],
        }
    )
    artifact = SurgicalLoRA().unlearn(prepared.adapter, _context(prepared, config))
    artifact.merge(prepared.adapter)
    result = ResurrectionAuditor().audit(
        prepared.adapter,
        artifact,
        prepared.samples,
        prepared.encodings,
        prepared.pool.forget,
        prepared.pool.adversarial_paraphrase,
        prepared.anchor_encoding,
        config.resurrection,
        config.evaluation.inference_steps,
        config.evaluation.guidance_scale,
    )
    statuses = {check.name: check for check in result.checks}
    assert statuses["cfg_guidance_sweep"].status == "SKIPPED"
    assert statuses["denoising_step_sweep"].status == "SKIPPED"
    assert "false" in statuses["adversarial_paraphrase_sweep"].reason
    assert statuses["quantization"].status == "SKIPPED"
    artifact.unmerge(prepared.adapter)


def test_disabled_quantization_never_reports_bf16_success(prepared) -> None:
    with pytest.raises(QuantizationUnavailable, match="disabled"):
        with quantized_transformer(prepared.adapter, "none", "int8"):
            pass


def test_quantization_check_divides_by_quantized_original_gap(
    monkeypatch, prepared, config_factory
) -> None:
    config = config_factory()
    artifact = SurgicalLoRA().unlearn(prepared.adapter, _context(prepared, config))
    artifact.merge(prepared.adapter)
    merged_state = _state(prepared.adapter)
    monkeypatch.setattr(
        "erasus.eval.resurrection._resolve_backend", lambda requested, mode: "torchao"
    )

    def fake_transform(module, mode: str) -> None:
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.add_(0.01)

    monkeypatch.setattr("erasus.eval.resurrection._apply_torchao", fake_transform)
    result = ResurrectionAuditor().audit(
        prepared.adapter,
        artifact,
        prepared.samples,
        prepared.encodings,
        prepared.pool.forget,
        prepared.pool.adversarial_paraphrase,
        prepared.anchor_encoding,
        config.resurrection,
        config.evaluation.inference_steps,
        config.evaluation.guidance_scale,
    )
    statuses = {check.name: check for check in result.checks}
    quant = statuses["quantization_int8"]
    assert quant.status == "COMPLETED"
    for prompt in prepared.pool.forget:
        row = quant.metrics["per_prompt"][prompt.id]
        assert row["quantized_original_gap"] != pytest.approx(row["original_gap"])
        expected = row["quantized_gap"] / (abs(row["quantized_original_gap"]) + 1e-12)
        assert row["remaining_ratio"] == pytest.approx(expected)
    assert artifact.merged
    _assert_state_equal(prepared.adapter, merged_state)
    artifact.unmerge(prepared.adapter)
