from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, NamedTuple

from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.traits.options import Options

from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModularDiffusionPipelineTypePipelineParameters,
)
from modular_diffusion_nodes_library.parameters.providers import Provider
from modular_diffusion_nodes_library.standard_parameters.flux2_klein_parameters import (
    Flux2KleinPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.flux2_parameters import (
    Flux2PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.flux3_parameters import (
    Flux3DistilledPipelineParameters,
    Flux3PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.flux_fill_parameters import (
    FluxFillPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.flux_kontext_parameters import (
    FluxKontextPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.flux_parameters import (
    FluxPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.hunyuan_video1_5_i2v_parameters import (
    HunyuanVideo15ImageToVideoPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.hunyuan_video1_5_parameters import (
    HunyuanVideo15PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.ltx2_parameters import LTX2PipelineParameters
from modular_diffusion_nodes_library.standard_parameters.ltx25_parameters import (
    LTX25DistilledPipelineParameters,
    LTX25FullPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.ltx_parameters import (
    LTXPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.minimax_h3_parameters import (
    MiniMaxH3PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.minimax_h3_ref2va_parameters import (
    MiniMaxH3Ref2VAPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.qwen_edit_parameters import (
    QwenEditPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.qwen_image21_parameters import QwenImage21PipelineParameters
from modular_diffusion_nodes_library.standard_parameters.qwen_parameters import (
    QwenPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.stable_diffusion_3_parameters import (
    StableDiffusion3PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.stable_diffusion_sdxl_parameters import (
    StableDiffusionXLPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.wan_animate_2_parameters import (
    WanAnimate2PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.wan_animate_parameters import (
    WanAnimatePipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.wan_i2v_parameters import (
    WanImageToVideoPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.wan_parameters import (
    WanPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.wan_vace_parameters import (
    WanVacePipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.z_image_parameters import (
    ZImagePipelineParameters,
)

if TYPE_CHECKING:
    from modular_diffusion_nodes_library.nodes.latent_diffusion_pipeline_builder_node import (
        LatentDiffusionPipelineBuilderNode,
    )
    from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
        ModularDiffusionPipelineTypePipelineParameters,
    )

logger = logging.getLogger("modular_diffusers_nodes_library")

# This code was copied from diffusers_nodes_library/common/parameters/diffusion/diffusion_pipeline_type_parameters.py.


class LatentPipelineTypeParameters(ABC):
    def __init__(self, node: LatentDiffusionPipelineBuilderNode):
        self._node = node
        self.did_pipeline_type_change = False
        self._pipeline_type_pipeline_params: ModularDiffusionPipelineTypePipelineParameters | None = None
        self.set_pipeline_type_pipeline_params(self.pipeline_types[0])

    @classmethod
    @abstractmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        raise NotImplementedError

    @property
    def pipeline_type_dict(self) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return self.__class__.get_pipeline_type_dict()

    @property
    def pipeline_types(self) -> list[str]:
        return list(self.pipeline_type_dict.keys())

    def raise_if_unsupported_pipeline_type(self, pipeline_type: str) -> None:
        if pipeline_type not in self.pipeline_type_dict:
            provider = self._node.get_parameter_value("provider")
            valid_pipeline_types = ", ".join(self.pipeline_types)
            msg = (
                f"Attempted to set pipeline_type on '{self._node.name}'. Failed with pipeline_type='{pipeline_type}' "
                f"because provider='{provider}' does not support it. Valid pipeline types: {valid_pipeline_types}."
            )
            logger.error(msg)
            raise ValueError(msg)

    def set_pipeline_type_pipeline_params(self, pipeline_type: str) -> None:
        self.raise_if_unsupported_pipeline_type(pipeline_type)

        self._pipeline_type_pipeline_params = self.pipeline_type_dict[pipeline_type](self._node)

    def bind_pipeline_type_choices(self) -> None:
        """Offer this provider's pipeline types on the node's pipeline_type parameter, changing only the node.

        A loaded pipeline_type carries whatever its save described, and saves from earlier releases describe
        it with no choices, so the saved value would otherwise reopen with no dropdown.
        """
        parameter = self._node.get_parameter_by_name("pipeline_type")
        if parameter is None:
            return
        options = parameter.find_elements_by_type(Options)
        if options:
            options[0].choices = self.pipeline_types
            return
        parameter.add_trait(Options(choices=self.pipeline_types))

    @property
    def pipeline_type_pipeline_params(self) -> ModularDiffusionPipelineTypePipelineParameters:
        if self._pipeline_type_pipeline_params is None:
            msg = "Pipeline type builder parameters not initialized. Ensure provider parameter is set."
            logger.error(msg)
            raise ValueError(msg)
        return self._pipeline_type_pipeline_params

    @property
    def pipeline_type_badge_message(self) -> str:
        """Per-provider badge message shown on the pipeline_type parameter. Override in each subclass."""
        return "Select a pipeline variant. Each variant loads different model weights."

    def add_input_parameters(self) -> None:
        pipeline_type_param = Parameter(
            name="pipeline_type",
            type="str",
            traits={Options(choices=self.pipeline_types)},
            tooltip="Specific pipeline variant within the selected provider (e.g. base, Fill, Edit). Determines which checkpoints and runtime parameters are exposed.",
            allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
        )
        pipeline_type_param.set_badge(
            variant="help",
            title="Pipeline variants",
            message=self.pipeline_type_badge_message,
        )
        self._node.add_parameter(pipeline_type_param)
        # add_parameter() may restore a stale cached allowed_modes (see
        # restore_cached_parameter_properties); re-widen after the fact so INPUT always wins.
        pipeline_type_param.allowed_modes = pipeline_type_param.allowed_modes | {ParameterMode.INPUT}

    def remove_input_parameters(self) -> None:
        self._node.remove_parameter_with_connection_cleanup("pipeline_type")
        self.pipeline_type_pipeline_params.remove_input_parameters()

    def before_value_set(self, parameter: Parameter, value: Any) -> None:
        if parameter.name == "pipeline_type":
            current_pipeline_type = self._node.get_parameter_value("pipeline_type")
            self.did_pipeline_type_change = current_pipeline_type != value

    def after_value_set(self, parameter: Parameter, value: Any, *, initial_setup: bool = False) -> None:
        if parameter.name != "pipeline_type" or not self.did_pipeline_type_change:
            return
        if initial_setup:
            self.set_pipeline_type_pipeline_params(value)
            self._rebuild_parameters_after_load()
            return
        self.regenerate_elements_for_pipeline_type(value)

    def _rebuild_parameters_after_load(self) -> None:
        """Rebuild, in place after a load, the parameters that a saved workflow can't restore faithfully

        Today this covers the model pickers, until the engine keeps their callbacks itself
        (https://github.com/griptape-ai/griptape-nodes-engine/issues/6468).
        """
        root = self._node.root_ui_element
        order = [element.name for element in root.children]

        for picker in self.pipeline_type_pipeline_params.model_pickers:
            picker_names = [picker._parameter_name, picker._download_param_name]  # noqa: SLF001
            values = {name: self._node.get_parameter_value(name) for name in picker_names}
            picker.remove_input_parameters()
            picker.add_input_parameters()
            for name, value in values.items():
                if value is not None:
                    self._node.set_parameter_value(name, value, initial_setup=True)

        self._node.reorder_elements(order)

    def regenerate_elements_for_pipeline_type(self, pipeline_type: str) -> None:
        self._node.save_parameter_properties()
        saved_incoming, saved_outgoing = self._node._save_connections()

        self.pipeline_type_pipeline_params.remove_input_parameters()
        self.set_pipeline_type_pipeline_params(pipeline_type)
        self.pipeline_type_pipeline_params.add_input_parameters()

        self._node._restore_connections(saved_incoming, saved_outgoing)

        self._node.reorder_parameters_by_groups()

        self._node.clear_parameter_cache()

    def get_config_kwargs(self) -> dict:
        return self.pipeline_type_pipeline_params.get_config_kwargs()


class LatentFluxPipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `FluxPipeline` — Standard text-to-image generation (FLUX.1-schnell or FLUX.1-dev). "
            "Supports ***ControlNet***, ***inpainting***, and ***ControlNet + inpainting*** via the "
            "Apply ControlNet and VAE Mask Encode nodes.\n"
            "- `FluxFillPipeline` — Dedicated inpainting pipeline. Requires a separate Fill checkpoint "
            "(e.g. `FLUX.1-Fill-dev`). Cannot be used with base model weights."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "FluxPipeline": FluxPipelineParameters,
            "FluxFillPipeline": FluxFillPipelineParameters,
            "FluxKontextPipeline": FluxKontextPipelineParameters,
        }


class LatentFlux2PipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `Flux2Pipeline` — Standard text-to-image generation.\n"
            "- `Flux2KleinPipeline` — Guided inpainting with reference image conditioning. "
            "Requires a dedicated Klein checkpoint (4B or 9B). Cannot be used with base Flux2 weights."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "Flux2Pipeline": Flux2PipelineParameters,
            "Flux2KleinPipeline": Flux2KleinPipelineParameters,
        }


class LatentFlux3PipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `Flux3Pipeline` — FLUX.3 Image Klein base, with classifier-free guidance and 50-step sampling.\n"
            "- `Flux3DistilledPipeline` — Step-distilled FLUX.3 Image Klein, with 16-step sampling and no negative prompt."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "Flux3Pipeline": Flux3PipelineParameters,
            "Flux3DistilledPipeline": Flux3DistilledPipelineParameters,
        }


class LatentHunyuanVideo15PipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `HunyuanVideo15Pipeline` — Text-to-video generation (Tencent HunyuanVideo 1.5).\n"
            "- `HunyuanVideo15ImageToVideoPipeline` — Image-to-video. Requires a dedicated I2V checkpoint. \n\n"
            "For first-frame conditioning, connect a Set Reference Media node to the "
            "`reference_images` input of Generate Latent."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "HunyuanVideo15Pipeline": HunyuanVideo15PipelineParameters,
            "HunyuanVideo15ImageToVideoPipeline": HunyuanVideo15ImageToVideoPipelineParameters,
        }


class LatentLTX2PipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `LTX2Pipeline` — Text-to-video and image-to-video generation (Lightricks LTX-Video 2.x).\n\n"
            "Supports HDR output via the Decode HDR node. "
            "Frame count must be a multiple of 8, plus 1 (e.g. 9, 17, 25, 33, 41…).\n\n"
            "- `LTX-2.5 Distilled` / `LTX-2.5 Full (SFT)` — Same `LTX2Pipeline`, built from the single gated "
            "`Lightricks/LTX-2.5-Diffusers` repo. Distilled loads the `transformer` subfolder; Full (SFT) loads "
            "`transformer_full`. Both always decode through the plain vae."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "LTX2Pipeline": LTX2PipelineParameters,
            "LTX-2.5 Distilled": LTX25DistilledPipelineParameters,
            "LTX-2.5 Full (SFT)": LTX25FullPipelineParameters,
        }


class LatentMiniMaxH3PipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `MiniMaxH3ModularPipeline` — Text-to-video and keyframe-to-video generation with a "
            "**jointly generated soundtrack** (MiniMax-H3).\n\n"
            "Video and audio come out of one denoising loop, and the Decode Media Latent node muxes "
            "them into a single MP4. The audio latent travels in the latent's metadata; operations "
            "that preserve metadata retain the soundtrack, while save/load does not.\n\n"
            "Fixed 24 fps, 5 to 15 seconds. Frame count is snapped up to the next `17 * n + 5` "
            "(124, 141, 158, … 345). Height and width must be multiples of 32 and default to "
            "MiniMax-H3's own canvas. Guidance is baked into the weights, so there is no "
            "`guidance_scale` and no `negative_prompt`. Image-to-video, ControlNet and inpainting are not "
            "supported. Video-to-video works from a MiniMax-H3 encoded video latent.\n"
            "- `MiniMaxH3Ref2VAModularPipeline` — Reference-to-video generation with a jointly generated soundtrack, "
            "conditioned on up to 9 images and up to 3 video clips. Clip audio is discarded."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "MiniMaxH3ModularPipeline": MiniMaxH3PipelineParameters,
            "MiniMaxH3Ref2VAModularPipeline": MiniMaxH3Ref2VAPipelineParameters,
        }


class LatentQwenPipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `QwenImage21Pipeline` — Text-to-image and image-conditioned generation with Qwen Image 2.1 or "
            "Qwen Image 2.1 Turbo. Supports up to 10 reference images, alpha-channel latents, Image-to-Image, "
            "partial denoising, and masked denoising; ControlNet and inpainting are not supported.\n"
            "- `QwenImagePipeline` — Text-to-image generation. "
            "Supports ***ControlNet***, ***inpainting***, and ***ControlNet + inpainting*** via the "
            "Apply ControlNet and VAE Mask Encode nodes.\n"
            "- `QwenImageEditPipeline` — Image editing conditioned on an input image and a text instruction. "
            "Requires a dedicated Edit checkpoint. Cannot be used with base Qwen weights. "
            "Does not support ControlNet."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "QwenImage21Pipeline": QwenImage21PipelineParameters,
            "QwenImagePipeline": QwenPipelineParameters,
            "QwenImageEditPipeline": QwenEditPipelineParameters,
        }


class LatentStableDiffusionPipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `StableDiffusionXLPipeline` — Text-to-image generation.\n\n"
            "Supports ***ControlNet***, ***inpainting***, and ***ControlNet + inpainting*** via the "
            "Apply ControlNet and VAE Mask Encode nodes."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "StableDiffusionXLPipeline": StableDiffusionXLPipelineParameters,
        }


class LatentStableDiffusion3PipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `StableDiffusion3Pipeline` — Text-to-image generation.\n\n"
            "Supports ***ControlNet***, ***inpainting***, and ***ControlNet + inpainting*** via the "
            "Apply ControlNet and VAE Mask Encode nodes."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "StableDiffusion3Pipeline": StableDiffusion3PipelineParameters,
        }


class LatentLTXPipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `LTXPipeline` — Text-to-video and image-to-video generation (Lightricks LTX-Video 1.x).\n\n"
            "Frame count must be a multiple of 8, plus 1 (e.g. 9, 17, 25, 33, 41…). "
            "For HDR output or the latest model, use the LTX2 provider instead."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "LTXPipeline": LTXPipelineParameters,
        }


class LatentWanPipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `WanPipeline` — Text-to-video generation (Alibaba WAN).\n"
            "- `WanImageToVideoPipeline` — Image-to-video. Requires a dedicated I2V checkpoint. "
            "Cannot be used with base WAN weights.\n"
            "- `WanAnimate2Pipeline` — WAN Animate 2: animates a character image with the motion of "
            "an ordinary driving video. Long videos run in overlapping segments. The distilled checkpoint "
            "defaults to 10 steps with no classifier-free guidance.\n\n"
            "For first/last-frame conditioning, connect a Set Reference Media node to the "
            "`reference_images` input of Generate Latent."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "WanPipeline": WanPipelineParameters,
            "WanAnimatePipeline": WanAnimatePipelineParameters,
            "WanAnimate2Pipeline": WanAnimate2PipelineParameters,
            "WanImageToVideoPipeline": WanImageToVideoPipelineParameters,
            "WanVACEPipeline": WanVacePipelineParameters,
        }


class LatentZImagePipelineTypeParameters(LatentPipelineTypeParameters):
    @property
    def pipeline_type_badge_message(self) -> str:
        return (
            "- `ZImagePipeline` — Text-to-image generation.\n\n"
            "Supports ***ControlNet***, ***inpainting***, and ***ControlNet + inpainting*** via the "
            "Apply ControlNet and VAE Mask Encode nodes."
        )

    @classmethod
    def get_pipeline_type_dict(cls) -> dict[str, type[ModularDiffusionPipelineTypePipelineParameters]]:
        return {
            "ZImagePipeline": ZImagePipelineParameters,
        }


MODULAR_PIPELINE_TYPE_PROVIDER_MAP: dict[Provider, type[LatentPipelineTypeParameters]] = {
    Provider.FLUX: LatentFluxPipelineTypeParameters,
    Provider.FLUX2: LatentFlux2PipelineTypeParameters,
    Provider.FLUX3: LatentFlux3PipelineTypeParameters,
    Provider.HUNYUAN_VIDEO_1_5: LatentHunyuanVideo15PipelineTypeParameters,
    Provider.LTX: LatentLTXPipelineTypeParameters,
    Provider.LTX2: LatentLTX2PipelineTypeParameters,
    Provider.MINIMAX_H3: LatentMiniMaxH3PipelineTypeParameters,
    Provider.QWEN: LatentQwenPipelineTypeParameters,
    Provider.STABLE_DIFFUSION: LatentStableDiffusionPipelineTypeParameters,
    Provider.STABLE_DIFFUSION_3: LatentStableDiffusion3PipelineTypeParameters,
    Provider.WAN: LatentWanPipelineTypeParameters,
    Provider.Z_IMAGE: LatentZImagePipelineTypeParameters,
}


def find_provider_for_pipeline_type(pipeline_type: str) -> str | None:
    for provider, params_cls in MODULAR_PIPELINE_TYPE_PROVIDER_MAP.items():
        if pipeline_type in params_cls.get_pipeline_type_dict():
            return provider
    return None


class PipelineTypeLocation(NamedTuple):
    provider: str
    pipeline_type: str


def find_pipeline_type_for_model(model: str) -> PipelineTypeLocation | None:
    for provider, params_cls in MODULAR_PIPELINE_TYPE_PROVIDER_MAP.items():
        for pipeline_type, pipeline_params_cls in params_cls.get_pipeline_type_dict().items():
            if pipeline_params_cls.offers_model(model):
                return PipelineTypeLocation(provider, pipeline_type)
    return None
