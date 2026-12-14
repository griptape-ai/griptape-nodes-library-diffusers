from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.traits.options import Options

from modular_diffusion_nodes_library.parameters.component_override_parameters import ComponentOverrideParameters
from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import (
    MODULAR_PIPELINE_TYPE_PROVIDER_MAP,
    LatentPipelineTypeParameters,
    find_pipeline_type_for_model,
    find_provider_for_pipeline_type,
)

if TYPE_CHECKING:
    from modular_diffusion_nodes_library.nodes.latent_diffusion_pipeline_builder_node import (
        LatentDiffusionPipelineBuilderNode,
    )

logger = logging.getLogger("modular_diffusers_nodes_library")


class LatentDiffusionPipelineBuilderParameters:
    def __init__(self, node: LatentDiffusionPipelineBuilderNode):
        self.provider_choices = list(MODULAR_PIPELINE_TYPE_PROVIDER_MAP.keys())
        self._node = node
        self._pipeline_type_parameters: LatentPipelineTypeParameters | None = None
        self._component_override_params = ComponentOverrideParameters(node)
        self.did_provider_change = False
        self.set_pipeline_type_parameters(self.provider_choices[0])

    def add_input_parameters(self) -> None:
        provider_param = Parameter(
            name="provider",
            type="str",
            traits={Options(choices=self.provider_choices)},
            tooltip="Select the model family (Flux, Qwen, SDXL, WAN, etc.) to build a pipeline for.",
            allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            ui_options={"placeholder_text": "Select Provider"},
        )
        provider_param.set_badge(
            variant="help",
            title="Choosing a provider",
            message=(
                "Each provider maps to a model family from a specific organization:\n\n"
                "- ***Flux / Flux2 / Flux Fill*** — Black Forest Labs. Image generation and inpainting.\n"
                "- ***Qwen / Qwen Edit*** — Alibaba. Image generation and image editing.\n"
                "- ***Stable Diffusion XL / SD3*** — Stability AI. Image generation.\n"
                "- ***WAN / WAN I2V*** — Alibaba. Text-to-video and image-to-video.\n"
                "- ***LTX / LTX2*** — Lightricks. Text-to-video and image-to-video.\n"
                "- ***ZImage*** — ZImage. Image generation and inpainting.\n\n"
                "The provider you select determines which pipeline types and model checkpoints "
                "are available in the fields below."
            ),
        )
        self._node.add_parameter(provider_param)

    def add_output_parameters(self) -> None:
        self._node.add_parameter(
            Parameter(
                name="pipeline",
                output_type="Pipeline Config",
                default_value=None,
                tooltip="Built and cached 🤗 Diffusion pipeline. Connect to a Generate Latents, Encode Media, or Decode Latents node etc.",
                allowed_modes={ParameterMode.OUTPUT},
                ui_options={"display_name": "pipeline"},
            )
        )

    def raise_if_unsupported_value(self, parameter: Parameter, value: Any) -> None:
        if parameter.name == "provider":
            self.raise_if_unsupported_provider(value)
        if parameter.name == "pipeline_type":
            self.pipeline_type_parameters.raise_if_unsupported_pipeline_type(value)

    def raise_if_unsupported_provider(self, provider: str) -> None:
        if provider not in MODULAR_PIPELINE_TYPE_PROVIDER_MAP:
            valid_providers = ", ".join(MODULAR_PIPELINE_TYPE_PROVIDER_MAP)
            msg = (
                f"Attempted to set provider on '{self._node.name}'. Failed with provider='{provider}' "
                f"because it is not a supported provider. Valid providers: {valid_providers}."
            )
            logger.error(msg)
            raise ValueError(msg)

    def set_pipeline_type_parameters(self, provider: str) -> None:
        self.raise_if_unsupported_provider(provider)

        provider_class = MODULAR_PIPELINE_TYPE_PROVIDER_MAP[provider]  # type: ignore[reportArgumentType]
        self._pipeline_type_parameters = provider_class(self._node)

    def sync_provider_for_pipeline_type(self, pipeline_type: str, *, initial_setup: bool = False) -> None:
        if pipeline_type in self.pipeline_type_parameters.pipeline_types:
            return

        provider = find_provider_for_pipeline_type(pipeline_type)
        if provider is None:
            logger.warning(
                "%s: Failed to sync provider for pipeline_type '%s', no provider lists it.",
                self._node.name,
                pipeline_type,
            )
            return

        self._node.set_parameter_value("provider", provider, initial_setup=initial_setup)

    def sync_pipeline_type_for_model(self, parameter: Parameter, model: Any, *, initial_setup: bool = False) -> None:
        """Move to the pipeline type that offers `model`, and its provider, when the current one does not.

        A worker replays a node's values in the order the orchestrator holds them, which can set `model`
        before `pipeline_type`. The dropdown then lists only the provider's default pipeline type's repos,
        and its Options converter would replace the saved model with the first of them.

        A model the dropdown lists is left alone: that is how a pipeline type's own picker sets its default
        while the type is being built, before it is installed here.
        """
        if not isinstance(model, str):
            return
        options = parameter.find_elements_by_type(Options)
        if options and model in options[0].choices:
            return
        if self.pipeline_type_parameters.pipeline_type_pipeline_params.offers_model(model):
            return
        location = find_pipeline_type_for_model(model)
        if location is None:
            return

        if location.provider != self._node.get_parameter_value("provider"):
            self._node.set_parameter_value("provider", location.provider, initial_setup=initial_setup)
        self._node.set_parameter_value("pipeline_type", location.pipeline_type, initial_setup=initial_setup)

    def before_value_set(self, parameter: Parameter, value: Any, *, initial_setup: bool = False) -> None:
        if parameter.name == "provider":
            current_provider = self._node.get_parameter_value("provider")
            self.did_provider_change = current_provider != value
        if parameter.name == "pipeline_type":
            # Runs before the base setter, whose Options converter would snap the value.
            self.sync_provider_for_pipeline_type(value, initial_setup=initial_setup)
        if parameter.name == "model":
            # Same reason: the converter snaps a model the current pipeline type's dropdown does not list.
            self.sync_pipeline_type_for_model(parameter, value, initial_setup=initial_setup)
        self.pipeline_type_parameters.before_value_set(parameter, value)

    def after_value_set(self, parameter: Parameter, value: Any, *, initial_setup: bool = False) -> None:
        # During initial_setup (workflow load), a saved script already contains the fully
        # resolved pipeline_type/model sub-parameters via explicit AddParameterToNodeRequest
        # and CreateConnectionRequest calls. Regenerating them here would redundantly tear down
        # and recreate connections (e.g. an incoming "pipeline_type" connection) that the script
        # already describes, corrupting the engine's connection bookkeeping.
        if parameter.name == "provider" and self.did_provider_change:
            if initial_setup:
                # The loaded parameters already belong to this provider; only the helper that reads them is
                # rebound, and pipeline_type offers this provider's choices.
                self.set_pipeline_type_parameters(value)
                self.pipeline_type_parameters.bind_pipeline_type_choices()
            else:
                self.regenerate_pipeline_type_parameters_for_provider(value)
        self.pipeline_type_parameters.after_value_set(parameter, value, initial_setup=initial_setup)

        if parameter.name in {"provider", "pipeline_type"}:
            # Component override ports are never re-serialized explicitly in a saved script,
            # so this must still run during initial_setup to add e.g. Flux's optional ports.
            self.refresh_component_override_ports(initial_setup=initial_setup)
            if initial_setup:
                # A saved script adds the pipeline-type parameters after the ones __init__ created, and the
                # refresh only reorders when the slots change.
                self._node.reorder_parameters_by_groups()

    def regenerate_pipeline_type_parameters_for_provider(self, provider: str, *, initial_setup: bool = False) -> None:
        # Save parameter properties and connections before removing parameters
        self._node.save_parameter_properties()
        saved_incoming, saved_outgoing = self._node._save_connections()

        self.pipeline_type_parameters.remove_input_parameters()
        self.set_pipeline_type_parameters(provider)
        self.pipeline_type_parameters.add_input_parameters()

        first_pipeline_type = self.pipeline_type_parameters.pipeline_types[0]
        self._node.set_parameter_value("pipeline_type", first_pipeline_type)

        # Restore connections after adding parameters
        self._node._restore_connections(saved_incoming, saved_outgoing, initial_setup=initial_setup)

        # Reorder parameters to maintain consistent layout
        self._node.reorder_parameters_by_groups()

        self._node.clear_parameter_cache()

    @property
    def pipeline_type_parameters(self) -> LatentPipelineTypeParameters:
        if self._pipeline_type_parameters is None:
            msg = "Pipeline type parameters not initialized. Ensure provider parameter is set."
            logger.error(msg)
            raise ValueError(msg)
        return self._pipeline_type_parameters

    def get_provider(self) -> str:
        return self._node.get_parameter_value("provider")

    def refresh_component_override_ports(self, *, initial_setup: bool = False) -> None:
        """Update component override ports to match the current pipeline type's slots."""
        slots = self.pipeline_type_parameters.pipeline_type_pipeline_params.get_component_slots()
        self._component_override_params.update_slots(slots, initial_setup=initial_setup)

    @property
    def component_override_params(self) -> ComponentOverrideParameters:
        return self._component_override_params

    def get_config_kwargs(self) -> dict:
        config = {
            **self.pipeline_type_parameters.get_config_kwargs(),
            "provider": self.get_provider(),
        }
        config.update(self._component_override_params.get_override_config_kwargs())
        return config
