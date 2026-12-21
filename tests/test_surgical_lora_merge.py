"""Training restoration, serialization, merge parity, and exact unmerge tests."""

from __future__ import annotations

import torch

from erasus.unlearners import (
    ClosedFormProjectionEdit,
    FlowESD,
    SurgicalLoRA,
    UnlearnContext,
)
from erasus.unlearners.base import PatchArtifact


def _context(prepared, config) -> UnlearnContext:
    return UnlearnContext(
        samples=prepared.samples,
        encodings=prepared.encodings,
        forget_ids=[item.id for item in prepared.pool.forget],
        retain_ids=[item.id for item in prepared.pool.hard_neighbour_retain[:2]],
        anchor_encoding=prepared.anchor_encoding,
        config=config.unlearner,
        target_blocks=["blocks.0"],
        projection_names=config.model.projection_names,
        timestep_window=(0.0, 1.0),
        sigmas=[0.5],
    )


def _state(adapter) -> dict:
    return {
        name: value.detach().cpu().clone()
        for name, value in adapter.transformer.state_dict().items()
    }


def _assert_state_equal(adapter, expected: dict) -> None:
    current = _state(adapter)
    assert current.keys() == expected.keys()
    for name in current:
        assert torch.equal(current[name], expected[name]), name


def _prediction(adapter, prepared) -> torch.Tensor:
    prompt_id = prepared.pool.forget[0].id
    sample = prepared.samples[prompt_id]
    sigma = torch.tensor([0.5])
    state = adapter.flow_state(sample, sigma)
    return adapter.predict_velocity(state, sigma, prepared.encodings[prompt_id])


def test_surgical_lora_serialization_merge_parity_and_exact_unmerge(
    prepared, config_factory, tmp_path
) -> None:
    config = config_factory()
    original = _state(prepared.adapter)
    artifact = SurgicalLoRA().unlearn(prepared.adapter, _context(prepared, config))
    _assert_state_equal(prepared.adapter, original)

    path = tmp_path / "patch.safetensors"
    artifact.save(path)
    loaded = PatchArtifact.load(path)
    assert loaded.kind == "low_rank"
    assert loaded.rank == config.unlearner.rank
    for key, value in artifact.tensors.items():
        assert torch.equal(value, loaded.tensors[key])

    attention_b = loaded.tensors["blocks.0.attn.out_proj::lora_b"]
    assert float(attention_b.abs().sum()) > 0.0
    loaded.attach(prepared.adapter)
    prepared.adapter.transformer.eval()
    with torch.no_grad():
        patched = _prediction(prepared.adapter, prepared)
    loaded.merge(prepared.adapter)
    with torch.no_grad():
        merged = _prediction(prepared.adapter, prepared)
    assert torch.allclose(patched, merged, atol=1e-4, rtol=1e-4)
    loaded.unmerge(prepared.adapter)
    _assert_state_equal(prepared.adapter, original)


def test_flow_esd_dense_patch_is_reversible(prepared, config_factory) -> None:
    config = config_factory(unlearner={"strategy": "flow_esd"})
    original = _state(prepared.adapter)
    artifact = FlowESD().unlearn(prepared.adapter, _context(prepared, config))
    _assert_state_equal(prepared.adapter, original)
    assert artifact.kind == "dense"
    artifact.merge(prepared.adapter)
    artifact.unmerge(prepared.adapter)
    _assert_state_equal(prepared.adapter, original)


def test_closed_form_patch_is_finite_and_reversible(prepared, config_factory) -> None:
    config = config_factory(unlearner={"strategy": "closed_form"})
    original = _state(prepared.adapter)
    artifact = ClosedFormProjectionEdit().unlearn(prepared.adapter, _context(prepared, config))
    _assert_state_equal(prepared.adapter, original)
    assert all(torch.isfinite(value).all() for value in artifact.tensors.values())
    artifact.merge(prepared.adapter)
    artifact.unmerge(prepared.adapter)
    _assert_state_equal(prepared.adapter, original)
