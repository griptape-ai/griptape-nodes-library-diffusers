"""A saved model that is not the first choice of its pipeline type must survive a load.

A worker runs a node by replaying its values onto a fresh copy, in the order the orchestrator holds them. For a
node reopened from a saved workflow that order sets `model` before `pipeline_type`, while the dropdown still
lists the provider's default pipeline type's repos. A load that snaps the model there builds a different
pipeline than the one the artist configured.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from griptape_nodes.retained_mode.events.execution_events import ExecuteNodeRequest, NodeMetadata
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from tests.test_load_without_graph_edits import (  # noqa: F401 - fixtures
    _create,
    _edit,
    _load,
    _serialize_and_delete,
    engine,
    flow,
)

NON_DEFAULT_MODELS = [
    ("WAN", "WanImageToVideoPipeline", "Wan-AI/Wan2.2-I2V-A14B-Diffusers"),
    ("WAN", "WanPipeline", "Wan-AI/Wan2.2-T2V-A14B-Diffusers"),
]


def _configured_builder(provider: str, pipeline_type: str, model: str) -> Any:
    node: Any = _create("LatentDiffusionPipelineBuilderNode", "builder")
    _edit(node, {"provider": provider, "pipeline_type": pipeline_type, "model": model})
    return node


@pytest.mark.usefixtures("flow")
@pytest.mark.parametrize(("provider", "pipeline_type", "model"), NON_DEFAULT_MODELS)
def test_builder_keeps_a_saved_model_that_is_not_its_first_choice(
    provider: str,
    pipeline_type: str,
    model: str,
) -> None:
    node = _configured_builder(provider, pipeline_type, model)
    saved_hash = node.get_parameter_value("pipeline").config_hash

    loaded: Any = _load(_serialize_and_delete(node))

    assert loaded.get_parameter_value("model") == model
    assert loaded.get_parameter_value("pipeline").config_hash == saved_hash


@pytest.mark.usefixtures("flow")
@pytest.mark.parametrize(("provider", "pipeline_type", "model"), NON_DEFAULT_MODELS)
def test_worker_copy_of_a_reopened_builder_keeps_the_saved_model(
    provider: str,
    pipeline_type: str,
    model: str,
) -> None:
    """Through the engine's own worker path: `_prepare_for_worker` on the orchestrator, `_load_worker_copy` on the worker."""
    # A workflow opened from disk reaches the orchestrator through the same load a worker uses, which leaves
    # `model` ahead of `pipeline_type` in its values.
    node: Any = _load(_serialize_and_delete(_configured_builder(provider, pipeline_type, model)))
    values = list(node.parameter_values)
    assert values.index("model") < values.index("pipeline_type")

    manager = GriptapeNodes.NodeManager()
    request = ExecuteNodeRequest(
        node_name=node.name, node_metadata=cast(NodeMetadata, dict(node.metadata)), parameter_values={}
    )
    assert manager._prepare_for_worker(node, request) is None  # noqa: SLF001

    workflow = manager.engine.current_workflow_or_none()
    assert workflow is not None
    flow_name = manager._create_worker_copy_flow(workflow, "builder_copy")  # noqa: SLF001
    assert isinstance(flow_name, str)
    request.node_name = "builder_copy"
    copy: Any = manager._load_worker_copy(workflow, request, flow_name)  # noqa: SLF001

    assert copy.get_parameter_value("model") == model
    assert copy.get_parameter_value("pipeline").config_hash == node.get_parameter_value("pipeline").config_hash


@pytest.mark.usefixtures("flow")
def test_setting_a_model_of_another_pipeline_type_moves_to_that_pipeline_type() -> None:
    node: Any = _create("LatentDiffusionPipelineBuilderNode", "builder")
    _edit(node, {"provider": "WAN", "pipeline_type": "WanPipeline"})

    _edit(node, {"model": "Wan-AI/Wan2.2-I2V-A14B-Diffusers"})

    assert node.get_parameter_value("provider") == "WAN"
    assert node.get_parameter_value("pipeline_type") == "WanImageToVideoPipeline"
    assert node.get_parameter_value("model") == "Wan-AI/Wan2.2-I2V-A14B-Diffusers"


@pytest.mark.usefixtures("flow")
def test_setting_a_model_of_another_provider_moves_to_that_provider() -> None:
    node: Any = _create("LatentDiffusionPipelineBuilderNode", "builder")
    _edit(node, {"provider": "Flux", "pipeline_type": "FluxPipeline"})

    _edit(node, {"model": "Wan-AI/Wan2.2-I2V-A14B-Diffusers"})

    assert node.get_parameter_value("provider") == "WAN"
    assert node.get_parameter_value("pipeline_type") == "WanImageToVideoPipeline"
    assert node.get_parameter_value("model") == "Wan-AI/Wan2.2-I2V-A14B-Diffusers"


@pytest.mark.usefixtures("flow")
def test_setting_a_model_no_pipeline_type_offers_leaves_provider_and_pipeline_type() -> None:
    node: Any = _create("LatentDiffusionPipelineBuilderNode", "builder")
    _edit(node, {"provider": "WAN", "pipeline_type": "WanImageToVideoPipeline"})

    _edit(node, {"model": "not-an-owner/not-a-repo"})

    assert node.get_parameter_value("provider") == "WAN"
    assert node.get_parameter_value("pipeline_type") == "WanImageToVideoPipeline"
