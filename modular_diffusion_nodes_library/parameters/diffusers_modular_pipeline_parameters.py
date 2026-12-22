from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModularDiffusionPipelineTypePipelineParameters,
)

if TYPE_CHECKING:
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline


class DiffusersModularPipelineParameters(ModularDiffusionPipelineTypePipelineParameters):
    """A pipeline type whose pipeline class is a Diffusers `ModularPipeline`.

    A subclass loads its components in `_build_modular_pipeline`, with the shared steps in
    `component_loading/modular_pipeline_loading.py`.
    """

    supported_workflows: ClassVar[tuple[str, ...]] = ()

    @classmethod
    def supports_build_from_overrides_only(cls) -> bool:
        """Loading always starts from the base repository's blocks, so overrides alone cannot build one."""
        return False

    @classmethod
    def build_pipeline_from_build_data(cls, build_data: dict[str, Any]) -> ModularPipeline:
        # The overrides are passed on as they are. `_build_modular_pipeline` loads them after its own
        # checks, in the data type the pipeline declares for each component.
        return cls._build_modular_pipeline(build_data, build_data.get("_component_overrides", {}))

    @classmethod
    @abstractmethod
    def _build_modular_pipeline(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> ModularPipeline:
        """Load the pipeline from the base repository, with `overrides` in place of its own components.

        Unlike `_build_pipeline_from_repo` in a classic pipeline type, which receives loaded
        overrides, this receives them not yet loaded, as `ComponentArtifact`s. Pass them to
        `add_overrides`, which loads them.
        """
        raise NotImplementedError

    @classmethod
    def _build_pipeline_from_repo(cls, build_data: dict[str, Any], overrides: dict[str, Any]) -> ModularPipeline:
        """Not used: `build_pipeline_from_build_data` calls `_build_modular_pipeline` instead."""
        msg = (
            f"Attempted to build {cls.pipeline_name()} with _build_pipeline_from_repo. "
            "Failed because a modular pipeline type is built with _build_modular_pipeline."
        )
        raise NotImplementedError(msg)
