from __future__ import annotations

import logging

from griptape_nodes.exe_types.node_types import BaseNode

from modular_diffusion_nodes_library.runtime_parameters.conditioning_runtime_parameter import (
    MediaGenConditioningRuntimeParameter,
)
from modular_diffusion_nodes_library.runtime_parameters.flux_runtime_parameters import (
    FluxPipelineRuntimeParameters,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import ConditioningMode

logger = logging.getLogger("diffusers_nodes_library")


class FluxKontextPipelineRuntimeParameters(FluxPipelineRuntimeParameters):
    def __init__(self, node: BaseNode):
        super().__init__(node)
        self._reference_images = MediaGenConditioningRuntimeParameter(
            node,
            param_name="reference_images",
            accepted_modes=(ConditioningMode.IMAGE,),
            tooltip=(
                "Context image for editing (when using noise input) or reference image for inpainting "
                "(when using inpaint mask input). Connect an image or a Set Reference Media node with one image. Optional."
            ),
            badge_title="Dual-purpose image input",
            badge_message=(
                "This input serves two roles depending on what else is connected:\n\n"
                "**Image editing** — connect a context image alongside a noise latent. "
                "Flux Kontext will use it as a reference to guide edits described in the prompt.\n\n"
                "**Inpainting** — connect a reference image alongside an inpaint mask. "
                "Flux Kontext will fill the masked region using the surrounding image context.\n\n"
                "Accepts a single image, either directly or from a **Set Reference Media** node set to one image."
            ),
        )

    def _add_input_parameters(self) -> None:
        super()._add_input_parameters()
        self._reference_images.add_input_parameters()

    def _remove_input_parameters(self) -> None:
        self._reference_images.remove_input_parameters()
        super()._remove_input_parameters()

    def validate_in_execution_environment(self) -> list[Exception] | None:
        errors = self._reference_images.validate_in_execution_environment()
        if errors:
            return errors

        payloads = self._reference_images.get_payloads()
        image_count = sum(len(payload.entries) for payload in payloads)
        if image_count > 1:
            return [
                ValueError(
                    f"Attempted to run Flux Kontext on '{self._node.name}'. "
                    f"Failed with {image_count} images connected to 'reference_images' because "
                    "Flux Kontext accepts a single image."
                )
            ]
        return None

    def _get_pipe_kwargs(self) -> dict:
        kwargs = super()._get_pipe_kwargs()
        kwargs.update(self._reference_images.get_pipe_kwargs())
        return kwargs
