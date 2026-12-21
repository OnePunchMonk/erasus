"""Checkpoint-free scheduler and latent-layout tests for the Diffusers adapter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from diffusers import FluxPipeline
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from torch import nn

from erasus.core.config import ModelConfig
from erasus.core.types import PromptEncoding, TrajectorySample
from erasus.models.diffusers_flow import DiffusersFlowDiTAdapter


def _dummy(family: str = "flux", cache_dir: str | None = None):
    adapter = DiffusersFlowDiTAdapter.__new__(DiffusersFlowDiTAdapter)
    adapter.config = ModelConfig(
        family=family,
        model_id="checkpoint-free-test",
        device="cpu",
        dtype="float32",
        height=32,
        width=32,
        cache_dir=cache_dir,
    )
    adapter.device = torch.device("cpu")
    adapter.dtype = torch.float32
    adapter.family = family
    adapter.vae_scale_factor = 8
    adapter.pipeline = SimpleNamespace(
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=16)),
        scheduler=FlowMatchEulerDiscreteScheduler(shift=1.0),
    )
    adapter._memory_cache = {}
    adapter._text_encoders_released = False
    return adapter


def test_flux_pack_unpack_round_trip() -> None:
    adapter = _dummy("flux")
    raw = torch.randn(2, 4, 4, 4)
    packed = raw.view(2, 4, 2, 2, 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(2, 4, 16)
    assert torch.equal(adapter._flux_unpack(packed), raw)


def test_actual_flow_scheduler_matches_canonical_path_and_target() -> None:
    adapter = _dummy("sd3")
    x_0 = torch.randn(2, 16, 4, 4)
    x_1 = torch.randn(2, 16, 4, 4)
    sample = TrajectorySample("fixed", x_0, x_1)
    sigma = torch.tensor([0.25, 0.75])
    original_timesteps = torch.tensor([123.0])
    original_sigmas = torch.tensor([0.123])
    adapter.scheduler.timesteps = original_timesteps
    adapter.scheduler.sigmas = original_sigmas
    state = adapter.flow_state(sample, sigma)
    broadcast = sigma.reshape(2, 1, 1, 1)
    expected = (1.0 - broadcast) * x_1 + broadcast * x_0
    assert torch.allclose(state, expected, atol=1e-6, rtol=1e-6)
    assert torch.equal(adapter.velocity_target(sample), x_0 - x_1)
    assert adapter.scheduler.timesteps is original_timesteps
    assert adapter.scheduler.sigmas is original_sigmas


def test_flux_image_ids_match_installed_pipeline() -> None:
    adapter = _dummy("flux")
    expected = FluxPipeline._prepare_latent_image_ids(1, 2, 2, torch.device("cpu"), torch.float32)
    actual = adapter._flux_img_ids(seq_len=4)
    assert torch.equal(actual, expected.squeeze(0))


def test_flux_initial_noise_is_deterministic_and_model_ready() -> None:
    adapter = _dummy("flux")
    first = adapter.initial_noise("prompt-a", 42)
    second = adapter.initial_noise("prompt-a", 42)
    other = adapter.initial_noise("prompt-b", 42)
    assert first.shape == (1, 4, 16)
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_flux_generation_preserves_packed_initial_latents() -> None:
    adapter = _dummy("flux")

    class FakePipeline:
        def __init__(self) -> None:
            self.transformer = SimpleNamespace(config=SimpleNamespace(in_channels=16))
            self.scheduler = FlowMatchEulerDiscreteScheduler(shift=1.0)
            self.captured = {}

        def __call__(self, **kwargs):
            self.captured.update(kwargs)
            return SimpleNamespace(images=kwargs["latents"])

    adapter.pipeline = FakePipeline()
    initial = torch.randn(1, 4, 16)
    encoding = PromptEncoding(embeddings=torch.randn(1, 2, 8))
    result = adapter.generate_latents(encoding, initial, 2, 1.0)
    assert adapter.pipeline.captured["latents"].shape == initial.shape
    assert result.shape == initial.shape
    assert torch.equal(result, initial)


def test_block_discovery_excludes_nested_dropout_module_lists() -> None:
    adapter = _dummy("sd3")

    class MockDiT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([nn.Module(), nn.Module()])
            block = self.transformer_blocks[0]
            block.attn = nn.Module()
            block.attn.to_out = nn.ModuleList([nn.Linear(2, 2), nn.Dropout()])
            block.ff = nn.Module()
            block.ff.net = nn.ModuleList([nn.Linear(2, 2), nn.Dropout(), nn.Linear(2, 2)])

    adapter.pipeline.transformer = MockDiT()
    adapter.config.target_block_patterns = ["transformer_blocks.*"]
    assert adapter.target_blocks() == ["transformer_blocks.0", "transformer_blocks.1"]


def test_cache_key_separates_dtypes() -> None:
    adapter = _dummy("sd3")
    float_key = adapter._cache_key(["prompt"])
    adapter.dtype = torch.bfloat16
    assert adapter._cache_key(["prompt"]) != float_key


def test_fractional_cfg_is_rejected_explicitly() -> None:
    adapter = _dummy("flux")
    with pytest.raises(ValueError, match=">= 1"):
        adapter.predict_velocity(
            torch.randn(1, 4, 16),
            torch.tensor([0.5]),
            PromptEncoding(embeddings=torch.randn(1, 2, 8)),
            guidance_scale=0.5,
        )


def test_cache_miss_after_text_encoder_release_is_explicit(tmp_path) -> None:
    adapter = _dummy("sd3", str(tmp_path))
    adapter._text_encoders_released = True
    with pytest.raises(RuntimeError, match="cache miss"):
        adapter.encode_prompts(["uncached prompt"])
