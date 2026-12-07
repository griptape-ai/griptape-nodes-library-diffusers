"""A component override on a device_map pipeline must end up on the device the map assigned it.

`from_pretrained(device_map="balanced", **overrides)` plans a device for each passed-in component
but uses it where it was loaded, and `optimize_diffusion_pipeline` skips placement for these
pipelines, so nothing else moves it. The `meta` device stands in for a GPU here.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("torch", reason="Uses execution dependencies; run in the execution environment.")

import torch  # noqa: E402

from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (  # noqa: E402
    ModularDiffusionPipelineTypePipelineParameters,
)


class _FakeOverrideArtifact:
    def materialize(self, *, pipeline_cls: type, slot: str) -> Any:  # noqa: ARG002
        return torch.nn.Linear(2, 2)


class _FakeDeviceMapPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    @classmethod
    def pipeline_cls(cls) -> type:  # type: ignore[override]
        return SimpleNamespace

    @classmethod
    def requires_device_map(cls) -> bool:
        return True

    @classmethod
    def _build_pipeline_from_repo(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> Any:  # noqa: ARG003
        # What diffusers hands back: repo components placed, passed-in ones left as they came.
        return SimpleNamespace(
            vae=torch.nn.Linear(2, 2, device="meta"),
            hf_device_map={"transformer": "meta", "vae": "meta"},
            **overrides,
        )


def _device_of(module: torch.nn.Module) -> torch.device:
    return next(module.parameters()).device


def test_override_moves_to_its_mapped_device() -> None:
    build_data = {"_component_overrides": {"transformer": _FakeOverrideArtifact()}}

    pipe: Any = _FakeDeviceMapPipelineParameters.build_pipeline_from_build_data(build_data)

    assert _device_of(pipe.transformer).type == "meta"


def test_override_left_alone_without_device_map() -> None:
    class _NoDeviceMap(_FakeDeviceMapPipelineParameters):
        @classmethod
        def requires_device_map(cls) -> bool:
            return False

    build_data = {"_component_overrides": {"transformer": _FakeOverrideArtifact()}}

    pipe: Any = _NoDeviceMap.build_pipeline_from_build_data(build_data)

    assert _device_of(pipe.transformer).type == "cpu"
