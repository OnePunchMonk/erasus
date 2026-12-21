"""Flow-convention and block/sigma sensitivity-scope verification."""

from __future__ import annotations

import pytest
import torch

from erasus.core.types import TrajectorySample
from erasus.runner import _profile
from erasus.selectors import SensitivityProfiler


def test_flow_state_finite_difference_matches_velocity_target(prepared) -> None:
    adapter = prepared.adapter
    sample = prepared.samples[prepared.pool.forget[0].id]
    sigma = torch.tensor([0.4])
    # The path is linear, so a wider central difference has no truncation error and
    # avoids exaggerating float32 subtraction round-off.
    epsilon = 0.05
    plus = adapter.flow_state(sample, sigma + epsilon)
    minus = adapter.flow_state(sample, sigma - epsilon)
    numerical_derivative = (plus - minus) / (2 * epsilon)
    expected = adapter.velocity_target(sample)
    assert torch.allclose(numerical_derivative, expected, atol=1e-5, rtol=1e-5)


def test_flow_state_rejects_mismatched_latents(prepared) -> None:
    sample = prepared.samples[prepared.pool.forget[0].id]
    broken = TrajectorySample("broken", sample.x_0, sample.x_1[:, :-1])
    with pytest.raises(ValueError, match="shape mismatch"):
        prepared.adapter.flow_state(broken, torch.tensor([0.5]))


def test_sensitivity_profile_selects_valid_topk_block_and_window(prepared, config_factory) -> None:
    config = config_factory()
    profile = SensitivityProfiler().profile(
        prepared.adapter,
        prepared.samples,
        prepared.encodings,
        [item.id for item in prepared.pool.forget],
        prepared.anchor_encoding,
        config.sensitivity,
    )
    assert len(profile.selected_blocks) == 1
    assert profile.selected_blocks[0] in prepared.adapter.target_blocks()
    assert profile.timestep_window == (0.0, 1.0)
    assert set(profile.block_scores) == set(prepared.adapter.target_blocks())
    assert all(score >= 0 for score in profile.block_scores.values())
    assert profile.timestep_scores["0.5"] >= 0


def test_disabled_sensitivity_uses_all_blocks(prepared, config_factory) -> None:
    config = config_factory(sensitivity={"enabled": False})
    profile = _profile(
        prepared.adapter,
        prepared,
        config,
        [item.id for item in prepared.pool.forget],
    )
    assert profile.selected_blocks == prepared.adapter.target_blocks()
    assert profile.timestep_window == (0.0, 1.0)
    assert profile.metadata["status"] == "DISABLED"
