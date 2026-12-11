"""Real pipeline types for tests to build artifacts from."""

from __future__ import annotations

from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModularDiffusionPipelineTypePipelineParameters,
)
from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import MODULAR_PIPELINE_TYPE_PROVIDER_MAP
from modular_diffusion_nodes_library.standard_parameters.stable_diffusion_sdxl_parameters import (
    StableDiffusionXLPipelineParameters,
)

# Saving a Full Pipeline asks the artifact's pipeline type whether it builds a modular pipeline,
# so an artifact that a test saves has to name a pipeline type that exists. This one is not modular.
STANDARD_PIPELINE_TYPE = StableDiffusionXLPipelineParameters


def selectable_pipeline_types() -> list[tuple[str, type[ModularDiffusionPipelineTypePipelineParameters]]]:
    """Every pipeline type the Build Pipeline node offers, each with a readable test id."""
    return [
        (f"{provider}-{pipeline_type}", pipeline_type_cls)
        for provider, params_cls in MODULAR_PIPELINE_TYPE_PROVIDER_MAP.items()
        for pipeline_type, pipeline_type_cls in params_cls.get_pipeline_type_dict().items()
    ]
