"""Node-side wiring for `ModelSelectionParameters`, shared by every node that hosts the picker."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from modular_diffusion_nodes_library.mixins.parameter_connection_preservation_mixin import (
    ParameterConnectionPreservationMixin,
)

if TYPE_CHECKING:
    from griptape_nodes.exe_types.core_types import Parameter

    from modular_diffusion_nodes_library.parameters.model_selection_parameters import ModelSelectionParameters


class ModelSelectionHostMixin(ParameterConnectionPreservationMixin):
    """Routes value sets through the picker and keeps its dynamic parameters reloadable.

    Copied from `LatentDiffusionPipelineBuilderNode.add_parameter` / `set_parameter_value`. A parameter
    added after `__init__` (pipeline_type, model, model_download) is marked user-defined, so a saved
    workflow replays it as an `AddParameterToNodeRequest`; that is what lets a reload rebind the picker
    without regenerating it.

    Hosts set `self._initializing = True` before calling `super().__init__`, assign
    `self.model_selection`, add its parameters, and set `self._initializing = False` at the end.
    """

    STATIC_PARAMS: ClassVar = ["provider"]
    START_PARAMS: ClassVar = ["provider", "pipeline_type", "model", "model_download"]

    model_selection: ModelSelectionParameters
    _initializing: bool

    def add_parameter(self, param: Parameter) -> None:
        if self._initializing:
            super().add_parameter(param)  # type: ignore[attr-defined]
            return

        if not self.does_name_exist(param.name):  # type: ignore[attr-defined]
            param.user_defined = True
            self.restore_cached_parameter_properties(param)
            super().add_parameter(param)  # type: ignore[attr-defined]

    def set_parameter_value(
        self,
        param_name: str,
        value: Any,
        *,
        initial_setup: bool = False,
        emit_change: bool = True,
        skip_before_value_set: bool = False,
    ) -> None:
        parameter = self.get_parameter_by_name(param_name)  # type: ignore[attr-defined]
        if parameter is None:
            return

        self.model_selection.before_value_set(parameter, value, initial_setup=initial_setup)
        super().set_parameter_value(  # type: ignore[attr-defined]
            param_name,
            value,
            initial_setup=initial_setup,
            emit_change=emit_change,
            skip_before_value_set=skip_before_value_set,
        )
        self.model_selection.after_value_set(parameter, value, initial_setup=initial_setup)
