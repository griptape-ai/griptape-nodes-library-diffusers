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
from modular_diffusion_nodes_library.utils import pipeline_utils  # noqa: E402


class _FakeOverrideArtifact:
    def materialize(self, *, pipeline_cls: type, slot: str, context: Any) -> Any:  # noqa: ARG002
        return torch.nn.Linear(2, 2)


class _FakeDeviceMapPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = "diffusers:WanPipeline"
    _repo_ids = ["org/model"]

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


class _FakeDiffusionPipeline:
    """Records the placement calls `optimize_diffusion_pipeline` makes on a DiffusionPipeline."""

    def __init__(self, hf_device_map: dict[str, Any] | None) -> None:
        self.hf_device_map = hf_device_map
        self.calls: list[str] = []

    def reset_device_map(self) -> None:
        self.calls.append("reset_device_map")
        self.hf_device_map = None

    def enable_model_cpu_offload(self) -> None:
        self.calls.append("enable_model_cpu_offload")

    def to(self, device: Any) -> None:  # noqa: ARG002
        self.calls.append("to")


def _optimize_on_cuda(monkeypatch: pytest.MonkeyPatch, pipe: Any) -> None:
    monkeypatch.setattr(pipeline_utils, "get_best_device", lambda: torch.device("cuda"))
    pipeline_utils.optimize_diffusion_pipeline(pipe, requires_device_map=True)


def test_device_map_with_a_cpu_component_falls_back_to_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = _FakeDiffusionPipeline({"transformer": "cpu", "text_encoder": 0, "vae": 0})

    _optimize_on_cuda(monkeypatch, pipe)

    assert pipe.calls == ["reset_device_map", "enable_model_cpu_offload"]


def test_overrides_only_build_falls_back_to_offload(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = _FakeDiffusionPipeline(None)

    _optimize_on_cuda(monkeypatch, pipe)

    assert pipe.calls == ["reset_device_map", "enable_model_cpu_offload"]


def test_device_map_on_the_gpu_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = _FakeDiffusionPipeline({"transformer": 0, "text_encoder": 1, "vae": 0})

    _optimize_on_cuda(monkeypatch, pipe)

    assert pipe.calls == []


def test_pipeline_without_offload_support_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    pipe = SimpleNamespace(hf_device_map={"transformer": "cpu"})

    _optimize_on_cuda(monkeypatch, pipe)

    assert pipe.hf_device_map == {"transformer": "cpu"}


def test_device_map_with_a_cpu_component_skips_the_build_time_move() -> None:
    class _CpuMappedTransformer(_FakeDeviceMapPipelineParameters):
        @classmethod
        def _build_pipeline_from_repo(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> Any:  # noqa: ARG003
            pipe = _FakeDiffusionPipeline({"transformer": 0, "text_encoder": "cpu"})
            pipe.transformer = overrides["transformer"]  # type: ignore[attr-defined]
            return pipe

    build_data = {"_component_overrides": {"transformer": _FakeOverrideArtifact()}}

    pipe: Any = _CpuMappedTransformer.build_pipeline_from_build_data(build_data)

    assert _device_of(pipe.transformer).type == "cpu"
