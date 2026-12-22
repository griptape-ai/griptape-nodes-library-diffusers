"""Every registered pipeline type must be buildable from component overrides alone.

A pipeline whose required `__init__` components are neither exposed as override ports
(`ALLOWED_COMPONENT_SLOTS`) nor auto-supplied by its params class
(`get_auto_supplied_components()`) cannot be built without touching a repo, which surfaces as a
confusing builder failure rather than an error at registration.

`verify_overridable_covers_required` reads the real pipeline class, so checking it imports
diffusers. That is why this lives in a test rather than as an import-time loop in
`pipelinetype_parameters`: the orchestrator imports that module for every node it builds, and
diffusers belongs in the execution environment only.
"""

from __future__ import annotations

import pytest

from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import (
    MODULAR_PIPELINE_TYPE_PROVIDER_MAP,
)
from modular_diffusion_nodes_library.parameters.providers import Provider
from tests.pipeline_type_cases import selectable_pipeline_types

pytest.importorskip(
    "diffusers",
    reason="Reads real diffusers classes; run `make test/exec` for the execution environment.",
)


@pytest.mark.parametrize(
    ("case_id", "pipeline_type_cls"), selectable_pipeline_types(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_overridable_covers_required(case_id: str, pipeline_type_cls: type) -> None:
    if not pipeline_type_cls.supports_build_from_overrides_only():
        pytest.skip(f"{case_id} opts out of building from overrides alone")
    pipeline_type_cls.verify_overridable_covers_required()


def test_flux3_picker_labels_map_to_real_modular_pipeline_classes() -> None:
    pipeline_types = MODULAR_PIPELINE_TYPE_PROVIDER_MAP[Provider.FLUX3].get_pipeline_type_dict()

    assert set(pipeline_types) == {"Flux3Pipeline", "Flux3DistilledPipeline"}
    assert pipeline_types["Flux3Pipeline"]._pipeline_cls_path.endswith(":Flux3ModularPipeline")
    assert pipeline_types["Flux3DistilledPipeline"]._pipeline_cls_path.endswith(":Flux3DistilledModularPipeline")


@pytest.mark.parametrize(
    ("case_id", "pipeline_type_cls"), selectable_pipeline_types(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_builds_modular_pipeline_matches_the_pipeline_class(case_id: str, pipeline_type_cls: type) -> None:
    # `builds_modular_pipeline` reads the class path so it works without diffusers. This holds it
    # to the real class, so a modular pipeline defined outside `diffusers.modular_pipelines` is caught.
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline

    is_modular = issubclass(pipeline_type_cls.pipeline_cls(), ModularPipeline)

    assert pipeline_type_cls.builds_modular_pipeline() == is_modular, case_id
