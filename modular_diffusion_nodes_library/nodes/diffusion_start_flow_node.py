from typing import Any

from griptape_nodes.exe_types.core_types import ParameterMode
from griptape_nodes.exe_types.node_types import StartNode

from modular_diffusion_nodes_library.mixins.model_selection_host_mixin import ModelSelectionHostMixin
from modular_diffusion_nodes_library.parameters.model_selection_parameters import ModelSelectionParameters


class DiffusionStartFlowNode(ModelSelectionHostMixin, StartNode):
    """A Start Flow that carries Build Pipeline's linked provider -> pipeline type -> model picker.

    Subclassing `StartNode` is what makes the engine treat it as a Start Flow, both when it extracts a
    workflow's shape and when a workflow node routes its inputs at run time. It offers every pipeline
    type, so any value a filtered outer node sends is valid here.
    """

    def __init__(self, name: str, metadata: dict[Any, Any] | None = None) -> None:
        if metadata is None:
            metadata = {}
        # Same as the standard Start Flow, so authors can still add prompt, seed and the rest.
        metadata["showaddparameter"] = True
        self._initializing = True
        super().__init__(name, metadata)

        self.model_selection = ModelSelectionParameters(
            self,
            supported_pipeline_types=None,
            modes={ParameterMode.PROPERTY, ParameterMode.OUTPUT},
        )
        self.model_selection.add_input_parameters()
        self._initializing = False

    def process(self) -> None:
        pass
