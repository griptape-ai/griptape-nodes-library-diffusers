"""`add_noise` is on by default, and WAN Animate 2 turns a step-0 noising into a fresh noise latent."""

from __future__ import annotations

from typing import Any

import pytest

from modular_diffusion_nodes_library.nodes.diffusion_pipeline_generate_latent_node import (
    DiffusionPipelineGenerateLatentNode,
)


@pytest.fixture
def torch_module() -> Any:
    torch_module = pytest.importorskip("torch", reason="Reads real torch tensors; run `make test/exec`.")
    if not hasattr(torch_module, "randn"):
        pytest.skip("Requires an installed PyTorch execution environment; run `make test/exec`.")
    return torch_module


@pytest.fixture
def wan_animate_2_driver(torch_module: Any) -> Any:  # noqa: ARG001
    pytest.importorskip(
        "diffusers.modular_pipelines.wan_animate_2", reason="Needs diffusers WAN Animate 2; run `make test/exec`."
    )
    from modular_diffusion_nodes_library.latent_pipeline_drivers.wan_animate_2 import WanAnimate2LatentPipelineDriver

    return WanAnimate2LatentPipelineDriver.__new__(WanAnimate2LatentPipelineDriver)


def test_generate_latent_add_noise_is_on_by_default() -> None:
    node = DiffusionPipelineGenerateLatentNode(name="generate")

    add_noise = node.get_parameter_by_name("add_noise")

    assert add_noise is not None
    assert add_noise.default_value is True
    assert node.get_parameter_value("add_noise") is True


def test_wan_animate_2_step_zero_returns_fresh_noise(
    monkeypatch: pytest.MonkeyPatch, torch_module: Any, wan_animate_2_driver: Any
) -> None:
    from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
    from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_types import GeneratorState

    source_shape = (1, 3, 81, 64, 64)
    input_latent = LatentArtifact.from_torch(torch_module.zeros(1, 16, 21, 8, 8), source_shape=source_shape)
    noise_latent = LatentArtifact.from_torch(torch_module.ones(1, 16, 21, 8, 8), source_shape=source_shape)
    generator_state = GeneratorState.from_seed(7)
    calls: list[tuple[tuple[int, ...], GeneratorState]] = []

    def fake_create_noise_latent(shape: tuple[int, ...], state: GeneratorState) -> LatentArtifact:
        calls.append((shape, state))
        return noise_latent

    monkeypatch.setattr(wan_animate_2_driver, "create_noise_latent", fake_create_noise_latent)

    result = wan_animate_2_driver.add_noise_to_latent(
        input_latent, generator_state, num_inference_steps=20, start_step=0
    )

    assert result is noise_latent
    assert calls == [(source_shape, generator_state)]


def test_wan_animate_2_later_start_step_raises_with_context(torch_module: Any, wan_animate_2_driver: Any) -> None:
    from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
    from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_types import GeneratorState

    input_latent = LatentArtifact.from_torch(torch_module.zeros(1, 16, 21, 8, 8), source_shape=(1, 3, 81, 64, 64))

    with pytest.raises(NotImplementedError, match=r"start_step=10"):
        wan_animate_2_driver.add_noise_to_latent(
            input_latent, GeneratorState.from_seed(7), num_inference_steps=20, start_step=10
        )
