"""Preconfigured workflow nodes that offer Build Pipeline's linked model selection.

The engine builds a workflow node's inputs from the JSON snapshot of the workflow's Start Flow
(`workflow_shape`), so they arrive as plain, fixed parameters. `DiffusionWorkflowNode` replaces the fixed
`provider`, `pipeline_type` and `model` with the live, filtered picker. Routing is unaffected: the engine
resolves routes from `workflow_surface` and parameter names, and the names stay the same.

The workflow behind each node must start with a `DiffusionStartFlowNode`, which hosts the unfiltered
picker on the inside, so any value the outer node sends is valid there.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from griptape_nodes.exe_types.core_types import ParameterMode
from griptape_nodes.exe_types.workflow_node import (
    WorkflowNode,
    WorkflowNodeDefinitionError,
    build_workflow_node_surface,
)
from griptape_nodes.node_library.workflow_registry import read_workflow_metadata

from modular_diffusion_nodes_library.mixins.model_selection_host_mixin import ModelSelectionHostMixin
from modular_diffusion_nodes_library.parameters.model_selection_parameters import (
    MODEL_SELECTION_PARAMETERS,
    ModelSelectionParameters,
)

if TYPE_CHECKING:
    from griptape_nodes.exe_types.workflow_node import WorkflowNodeLiveRoutes, WorkflowNodeSurface
    from griptape_nodes.node_library.workflow_registry import WorkflowMetadata

LIBRARY_ROOT = Path(__file__).parents[2]

# The download button the inner picker adds. A value for it means nothing, so it is neither an input on
# the outer node nor routed into the workflow.
DROPPED_FROM_SURFACE: tuple[str, ...] = ("model_download",)


def surface_for(workflow_metadata: WorkflowMetadata) -> WorkflowNodeSurface:
    """The engine's surface for the workflow, minus the parameters the outer node does not route.

    Raises:
        WorkflowNodeDefinitionError: The workflow's Start node does not expose a bare provider,
            pipeline_type or model, so the live picker would have nothing to route to.
    """
    surface = build_workflow_node_surface(workflow_metadata)
    missing = [name for name in MODEL_SELECTION_PARAMETERS if name not in surface.parameters]
    if missing:
        msg = (
            f"Attempted to build a model-selection node from workflow '{workflow_metadata.name}'. Failed because "
            f"its Start node exposes no {missing}. Start the workflow with a single Start Diffusion Flow node, "
            "then save it."
        )
        raise WorkflowNodeDefinitionError(msg)

    parameters = {
        name: surface_parameter
        for name, surface_parameter in surface.parameters.items()
        if name not in DROPPED_FROM_SURFACE
    }
    return surface._replace(parameters=parameters)


class DiffusionWorkflowNode(ModelSelectionHostMixin, WorkflowNode):
    """A workflow node whose provider, pipeline type and model are Build Pipeline's linked dropdowns.

    Being a `WorkflowNode` is what makes the engine run it on the orchestrator, outside the library
    worker: only that process can import and start the workflow as a subflow.
    """

    # The pipeline types this node's workflow supports. Subclasses set it.
    supported_pipeline_types: ClassVar[list[str]]

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        self._initializing = True
        super().__init__(name, metadata)

        # WorkflowNode.__init__ added fixed copies of these from the saved shape; the live picker
        # takes their place under the same names.
        for parameter_name in MODEL_SELECTION_PARAMETERS:
            self.remove_parameter_element_by_name(parameter_name)
        self.model_selection = ModelSelectionParameters(
            self,
            supported_pipeline_types=self.supported_pipeline_types,
            modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
        )
        self.model_selection.add_input_parameters()
        self.reorder_parameters_by_groups()
        self._initializing = False

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []
        for parameter_name in MODEL_SELECTION_PARAMETERS:
            if self.get_parameter_by_name(parameter_name) is None or not self.get_parameter_value(parameter_name):
                errors.append(
                    ValueError(
                        f"Attempted to run '{self.name}'. Failed because '{parameter_name}' has no value. "
                        "Pick a provider, pipeline type and model."
                    )
                )

        base_errors = super().validate_before_node_run()
        if base_errors:
            errors.extend(base_errors)
        return errors or None

    def _apply_inputs(self, subflow_name: str, live_routes: WorkflowNodeLiveRoutes) -> None:
        # The inner Start node must receive provider, then pipeline type, then model: a provider change
        # resets the pipeline type, and a pipeline-type change replaces the model picker. The saved
        # shape's order is whatever the author's edits left, so it is not relied on.
        ordered = {name: live_routes.inputs[name] for name in MODEL_SELECTION_PARAMETERS if name in live_routes.inputs}
        for name, route in live_routes.inputs.items():
            if name not in ordered:
                ordered[name] = route
        super()._apply_inputs(subflow_name, live_routes._replace(inputs=ordered))


class DiffusionText2ImageNode(DiffusionWorkflowNode):
    """Generate an image from a text prompt, with linked provider, pipeline type and model selection."""

    workflow_file_path = LIBRARY_ROOT / "preconfigured_workflows" / "text2imagedynamic.py"
    workflow_metadata = read_workflow_metadata(workflow_file_path)
    workflow_surface = surface_for(workflow_metadata)
    # The same list the existing Text to Image node offers.
    supported_pipeline_types: ClassVar[list[str]] = [
        "FluxPipeline",
        "FluxKontextPipeline",
        "Flux2Pipeline",
        "Flux2KleinPipeline",
        "QwenImagePipeline",
        "StableDiffusionXLPipeline",
        "StableDiffusion3Pipeline",
        "ZImagePipeline",
    ]
