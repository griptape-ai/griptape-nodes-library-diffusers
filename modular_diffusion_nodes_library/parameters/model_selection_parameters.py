"""Build Pipeline's linked provider -> pipeline type -> model picker, for nodes other than Build Pipeline.

Preconfigured workflow nodes need the same three linked dropdowns (and the HuggingFace download button)
that Build Pipeline offers, but none of its component-override ports, badges or config kwargs. This
component reuses the per-provider `LatentPipelineTypeParameters` classes unchanged, so the model picker,
catalog gating and repo lists are exactly Build Pipeline's. What it adds is a filter: a host can offer
only some pipeline types (Text to Image must not list video models).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.traits.options import Options

from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import (
    MODULAR_PIPELINE_TYPE_PROVIDER_MAP,
    LatentPipelineTypeParameters,
    find_provider_for_pipeline_type,
)

if TYPE_CHECKING:
    from modular_diffusion_nodes_library.nodes.diffusion_start_flow_node import DiffusionStartFlowNode
    from modular_diffusion_nodes_library.nodes.diffusion_workflow_node import DiffusionWorkflowNode

logger = logging.getLogger("modular_diffusers_nodes_library")

# The three parameters the picker owns, in the order a value must reach them: a provider change resets
# the pipeline type, and a pipeline-type change replaces the model picker.
MODEL_SELECTION_PARAMETERS: tuple[str, ...] = ("provider", "pipeline_type", "model")


class ModelSelectionParameters:
    def __init__(
        self,
        node: DiffusionStartFlowNode | DiffusionWorkflowNode,
        *,
        supported_pipeline_types: list[str] | None,
        modes: set[ParameterMode],
    ) -> None:
        self._node = node
        self._supported_pipeline_types = supported_pipeline_types
        self._modes = modes
        self.did_provider_change = False
        self.provider_choices = self._build_provider_choices()
        self._pipeline_type_parameters = self._build_pipeline_type_parameters(self.provider_choices[0])

    def _build_provider_choices(self) -> list[str]:
        if self._supported_pipeline_types is None:
            return [str(provider) for provider in MODULAR_PIPELINE_TYPE_PROVIDER_MAP]

        providers: list[str] = []
        for pipeline_type in self._supported_pipeline_types:
            provider = find_provider_for_pipeline_type(pipeline_type)
            if provider is None:
                logger.warning(
                    "%s: Attempted to offer pipeline type '%s'. Skipped it because no provider lists it.",
                    self._node.name,
                    pipeline_type,
                )
                continue
            if str(provider) not in providers:
                providers.append(str(provider))
        return providers

    def pipeline_type_choices(self, provider: str) -> list[str]:
        provider_types = list(MODULAR_PIPELINE_TYPE_PROVIDER_MAP[provider].get_pipeline_type_dict())  # type: ignore[reportArgumentType]
        if self._supported_pipeline_types is None:
            return provider_types
        return [pipeline_type for pipeline_type in self._supported_pipeline_types if pipeline_type in provider_types]

    def _build_pipeline_type_parameters(self, provider: str) -> LatentPipelineTypeParameters:
        provider_class = MODULAR_PIPELINE_TYPE_PROVIDER_MAP[provider]  # type: ignore[reportArgumentType]
        # The provider classes are typed for Build Pipeline, but only use the node's generic
        # parameter and connection methods, which every host provides.
        return provider_class(self._node)  # type: ignore[reportArgumentType]

    def add_input_parameters(self) -> None:
        # No default_value, matching Build Pipeline: the first value set must count as a change, or
        # choosing the provider already displayed would never add pipeline_type and model.
        self._node.add_parameter(
            Parameter(
                name="provider",
                type="str",
                traits={Options(choices=self.provider_choices)},
                tooltip="Select the model family to generate with. It determines the pipeline types and models offered below.",
                allowed_modes=set(self._modes),
                ui_options={"placeholder_text": "Select Provider"},
            )
        )

    def before_value_set(self, parameter: Parameter, value: Any, *, initial_setup: bool = False) -> None:  # noqa: ARG002 - mirrors the host's hook signature
        if parameter.name == "provider":
            self.did_provider_change = self._node.get_parameter_value("provider") != value
        self._pipeline_type_parameters.before_value_set(parameter, value)

    def after_value_set(self, parameter: Parameter, value: Any, *, initial_setup: bool = False) -> None:
        # During initial_setup (workflow load) the saved script has already re-added pipeline_type and
        # model for the saved provider, so only the helpers that read them are rebound.
        if parameter.name == "provider" and self.did_provider_change:
            if initial_setup:
                self._pipeline_type_parameters = self._build_pipeline_type_parameters(value)
                self._narrow_pipeline_type_choices(value)
            else:
                self._regenerate_for_provider(value)
        self._pipeline_type_parameters.after_value_set(parameter, value, initial_setup=initial_setup)
        if parameter.name in {"provider", "pipeline_type"}:
            # A pipeline-type change recreates the model picker with the HuggingFace default modes.
            self._widen_modes()

    def _regenerate_for_provider(self, provider: str) -> None:
        self._node.save_parameter_properties()
        saved_incoming, saved_outgoing = self._node._save_connections()

        self._pipeline_type_parameters.remove_input_parameters()
        self._pipeline_type_parameters = self._build_pipeline_type_parameters(provider)
        self._pipeline_type_parameters.add_input_parameters()
        self._narrow_pipeline_type_choices(provider)
        self._widen_modes()

        self._node.set_parameter_value("pipeline_type", self.pipeline_type_choices(provider)[0])

        self._node._restore_connections(saved_incoming, saved_outgoing)
        self._node.reorder_parameters_by_groups()
        self._node.clear_parameter_cache()

    def _narrow_pipeline_type_choices(self, provider: str) -> None:
        """Offer only the supported pipeline types, changing the dropdown but not the value."""
        parameter = self._node.get_parameter_by_name("pipeline_type")
        if parameter is None:
            return

        choices = self.pipeline_type_choices(provider)
        options = parameter.find_elements_by_type(Options)
        if options:
            options[0].choices = choices
        else:
            parameter.add_trait(Options(choices=choices))

    def _widen_modes(self) -> None:
        for name in MODEL_SELECTION_PARAMETERS:
            parameter = self._node.get_parameter_by_name(name)
            if parameter is not None:
                parameter.allowed_modes = parameter.allowed_modes | self._modes
