"""`ignore_input_seed` makes a chained Generate Latent draw its noise from its own seed."""

from __future__ import annotations

from typing import Any

import pytest
from griptape_nodes.exe_types.core_types import Parameter

from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
from modular_diffusion_nodes_library.artifact_utils.masked_latent_artifact import MaskedLatentArtifact
from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_types import (
    META_DRIVER_KEY,
    GeneratorState,
    without_generator_state,
)
from modular_diffusion_nodes_library.nodes.diffusion_pipeline_generate_latent_node import (
    DiffusionPipelineGenerateLatentNode,
)
from modular_diffusion_nodes_library.parameters import generate_latent_parameters

DRIVER_NAME = "FakeDriver"
SOURCE_SHAPE = (1, 3, 64, 64)
UPSTREAM_SEED = 1


@pytest.fixture(autouse=True)
def torch_module() -> Any:
    torch_module = pytest.importorskip("torch", reason="Reads real torch tensors; run `make test/exec`.")
    if not hasattr(torch_module, "randn"):
        pytest.skip("Requires an installed PyTorch execution environment; run `make test/exec`.")
    return torch_module


class FakeDriver:
    """Adds seeded noise when noising and again when denoising, so the output shows which seed each used."""

    def add_noise_to_latent(
        self,
        latent: LatentArtifact,
        generator_state: GeneratorState,
        num_inference_steps: int,  # noqa: ARG002
        start_step: int,  # noqa: ARG002
    ) -> LatentArtifact:
        return self._add_noise(latent, generator_state)

    def denoise_latent(
        self,
        latent: LatentArtifact,
        num_inference_steps: int,  # noqa: ARG002
        generator_state: GeneratorState,
        **kwargs: Any,  # noqa: ARG002
    ) -> LatentArtifact:
        # Drivers prefer the state on the latent when denoising with a mask.
        return self._add_noise(latent, GeneratorState.from_artifact(latent) or generator_state)

    def _add_noise(self, latent: LatentArtifact, generator_state: GeneratorState) -> LatentArtifact:
        import torch

        generator = generator_state.to_generator()
        noised = latent.to_torch() + torch.randn(latent.shape, generator=generator)
        return _make_latent(noised, GeneratorState.from_generator(generator))


def _make_latent(tensor: Any, generator_state: GeneratorState) -> LatentArtifact:
    meta = {META_DRIVER_KEY: DRIVER_NAME, DRIVER_NAME: {"kind": "image_latents", **generator_state.as_meta()}}
    return LatentArtifact.from_torch(tensor, source_shape=SOURCE_SHAPE, meta=meta)


@pytest.fixture
def upstream_latent(torch_module: Any) -> LatentArtifact:
    return _make_latent(torch_module.zeros(1, 4, 8, 8), GeneratorState.from_seed(UPSTREAM_SEED))


def _generate(
    monkeypatch: pytest.MonkeyPatch, input_latent: Any, *, seed: int, ignore_input_seed: bool, add_noise: bool
) -> Any:
    monkeypatch.setattr(generate_latent_parameters, "create_driver", lambda *_args: FakeDriver())
    node = DiffusionPipelineGenerateLatentNode(name="generate")
    for name, value in {"num_inference_steps": 20, "seed": seed}.items():
        node.add_parameter(Parameter(name=name, type="int", default_value=value, tooltip=name))
    node.set_parameter_value("input_latent", input_latent)
    node.set_parameter_value("start_step", 10)
    node.set_parameter_value("add_noise", add_noise)
    node.set_parameter_value("ignore_input_seed", ignore_input_seed)

    node.latent_parameter.process_pipeline(pipe=object(), pipeline_class=None, pipe_kwargs={})  # type: ignore[arg-type]

    return node.parameter_output_values["output_latent"].to_torch()


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("add_noise", [False, True])
def test_seed_changes_the_result_when_ignoring_the_input_seed(
    monkeypatch: pytest.MonkeyPatch, torch_module: Any, upstream_latent: LatentArtifact, add_noise: bool, masked: bool
) -> None:
    input_latent: Any = upstream_latent
    if masked:
        input_latent = MaskedLatentArtifact(source_latent=upstream_latent)

    first = _generate(monkeypatch, input_latent, seed=7, ignore_input_seed=True, add_noise=add_noise)
    repeat = _generate(monkeypatch, input_latent, seed=7, ignore_input_seed=True, add_noise=add_noise)
    other_seed = _generate(monkeypatch, input_latent, seed=8, ignore_input_seed=True, add_noise=add_noise)

    assert torch_module.equal(first, repeat)
    assert not torch_module.equal(first, other_seed)


def test_noising_and_denoising_draw_different_noise(
    monkeypatch: pytest.MonkeyPatch, torch_module: Any, upstream_latent: LatentArtifact
) -> None:
    result = _generate(monkeypatch, upstream_latent, seed=7, ignore_input_seed=True, add_noise=True)

    generator = torch_module.Generator().manual_seed(7)
    expected = torch_module.randn(1, 4, 8, 8, generator=generator)
    expected = expected + torch_module.randn(1, 4, 8, 8, generator=generator)
    assert torch_module.equal(result, expected)


def test_chained_run_continues_the_input_seed_by_default(
    monkeypatch: pytest.MonkeyPatch, torch_module: Any, upstream_latent: LatentArtifact
) -> None:
    node = DiffusionPipelineGenerateLatentNode(name="default")
    assert node.get_parameter_value("ignore_input_seed") is False

    first = _generate(monkeypatch, upstream_latent, seed=7, ignore_input_seed=False, add_noise=True)
    other_seed = _generate(monkeypatch, upstream_latent, seed=8, ignore_input_seed=False, add_noise=True)

    assert torch_module.equal(first, other_seed)


def test_without_generator_state_keeps_other_metadata(upstream_latent: LatentArtifact) -> None:
    result = without_generator_state(upstream_latent)

    assert GeneratorState.from_artifact(result) is None
    assert result.metadata[DRIVER_NAME] == {"kind": "image_latents"}
    assert result.source_shape == SOURCE_SHAPE
    assert GeneratorState.from_artifact(upstream_latent) is not None
