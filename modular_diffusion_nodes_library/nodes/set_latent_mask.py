from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from griptape.artifacts import ImageUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterGroup, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.exe_types.param_types.parameter_bool import ParameterBool
from griptape_nodes.exe_types.param_types.parameter_float import ParameterFloat
from griptape_nodes.exe_types.param_types.parameter_string import ParameterString
from griptape_nodes.traits.options import Options

from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
from modular_diffusion_nodes_library.artifact_utils.masked_latent_artifact import MaskedLatentArtifact
from modular_diffusion_nodes_library.mixins.success_failure_execution_mixin import SuccessFailureExecutionMixin
from modular_diffusion_nodes_library.utils.image_utils import (
    apply_mask_transformations,
    extract_channel_from_image,
    load_image_from_url_artifact,
)
from modular_diffusion_nodes_library.utils.pillow_utils import image_artifact_to_pil, pil_to_image_artifact
from modular_diffusion_nodes_library.utils.video_utils import load_video_frames_from_url_artifact

if TYPE_CHECKING:
    from PIL import Image as PILImage  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")


class SetLatentMaskNode(SuccessFailureExecutionMixin, SuccessFailureNode):
    """Bundle an encoded latent with a mask image."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        latent_param = Parameter(
            name="input_latent",
            input_types=["LatentArtifact"],
            type="LatentArtifact",
            tooltip="Image or video latent e.g. produced by Encode Media Latent.",
            allowed_modes={ParameterMode.INPUT},
            hide_property=True,
        )
        latent_param.set_badge(
            variant="help",
            title="Use an encoded latent",
            message="Connect the `output_latent` output of ***Encode Media***.",
        )
        self.add_parameter(latent_param)
        mask_param = Parameter(
            name="mask",
            input_types=["ImageUrlArtifact", "VideoUrlArtifact"],
            type="ImageUrlArtifact",
            tooltip="Mask image or video. White marks the selected region, black marks the rest, and gray is partial.",
            allowed_modes={ParameterMode.INPUT, ParameterMode.OUTPUT},
            hide_property=True,
        )
        mask_param.set_badge(
            variant="help",
            title="Mask convention",
            message=(
                "- ***White*** — fully selected\n"
                "- ***Black*** — not selected\n"
                "- ***Gray*** — partially selected\n\n"
                "An image mask repeats over every video frame. A video mask changes over time and is resized to the "
                "latent's frame count. The output mask previews the first video-mask frame."
            ),
        )
        self.add_parameter(mask_param)

        with ParameterGroup(name="mask_options") as mask_options:
            channel_param = ParameterString(
                name="channel",
                tooltip="Channel to extract from the mask image as blend weight.",
                default_value="red",
                ui_options={"expander": True, "edit_mask": True, "edit_mask_paint_mask": True},
            )
            channel_param.add_trait(Options(choices=["red", "green", "blue", "alpha"]))

            ParameterBool(name="invert_mask", default_value=False)
            ParameterFloat(name="grow_shrink", default_value=0, slider=True, min_val=-100, max_val=100)
            ParameterFloat(name="blur_mask", default_value=0, slider=True, min_val=0, max_val=100)

        self.add_node_element(mask_options)

        self.add_parameter(
            Parameter(
                name="output_mask",
                output_type="ImageUrlArtifact",
                tooltip=(
                    "The mask after channel selection, invert, grow/shrink, and blur have been applied. "
                    "For a video mask, this previews the first frame."
                ),
                allowed_modes={ParameterMode.OUTPUT},
            )
        )

        latents_param = Parameter(
            name="output_latent",
            output_type="MaskedLatentArtifact",
            tooltip="The input latent bundled with the processed mask.",
            allowed_modes={ParameterMode.OUTPUT},
            serializable=False,
        )
        self.add_parameter(latents_param)
        self._create_status_parameters()

        placeholder = MaskedLatentArtifact()
        self.set_parameter_value("output_latent", placeholder, initial_setup=True)
        self.parameter_output_values["output_latent"] = placeholder

    def validate_before_node_run(self) -> list[Exception] | None:
        return None

    def validate_in_execution_environment(self) -> list[Exception] | None:
        errors: list[Exception] = []
        latent = None
        mask_artifact = None
        try:
            latent = self._get_input_latent()
        except ValueError as err:
            errors.append(err)
        try:
            mask_artifact = self._get_mask_artifact()
        except ValueError as err:
            errors.append(err)
        if errors:
            return errors
        if isinstance(mask_artifact, VideoUrlArtifact) and latent is not None:
            latent_shape = latent.shape
            source_shape = latent.source_shape
            if len(latent_shape) != 5 or len(source_shape) != 5:
                return [
                    ValueError(
                        f"Attempted to validate 'mask_image' on '{self.name}'. Failed with video mask and latent "
                        f"shape={latent_shape}, source_shape={source_shape} because a video mask requires an "
                        "unpacked 5-D video latent [B, C, T_lat, H, W] and a 5-D video source shape."
                    )
                ]
        return None

    def process(self) -> AsyncResult:
        self._clear_execution_status()
        yield lambda: self._run_with_status(
            self._encode,
            success_msg="Set Latent Mask completed successfully.",
            failure_log="Set Latent Mask failed",
            logger=logger,
        )

    def _encode(self) -> None:
        source_latent = self._get_input_latent()
        mask_artifact_input = self._get_mask_artifact()
        if isinstance(mask_artifact_input, VideoUrlArtifact):
            mask_frames = self._get_mask_frames(mask_artifact_input, source_latent)
            mask_preview = mask_frames[0]
        else:
            mask_preview = self._get_mask()
            mask_frames = None

        mask_artifact = pil_to_image_artifact(mask_preview, filename="set_latent_mask.png")
        self.set_parameter_value("output_mask", mask_artifact)
        self.parameter_output_values["output_mask"] = mask_artifact

        artifact = MaskedLatentArtifact(
            mask=mask_preview if mask_frames is None else tuple(mask_frames),
            source_latent=source_latent,
        )
        self.set_parameter_value("output_latent", artifact)
        self.parameter_output_values["output_latent"] = artifact

    def _get_input_latent(self) -> LatentArtifact:
        latent = self.get_parameter_value("input_latent")
        if latent is None:
            msg = f"Attempted to read 'input_latent' on '{self.name}'. Failed because no latent is connected."
            raise ValueError(msg)
        if not isinstance(latent, LatentArtifact):
            msg = (
                f"Attempted to read 'input_latent' on '{self.name}'. Failed because it is a "
                f"{type(latent).__name__}, not a LatentArtifact from Encode Media Latent."
            )
            raise ValueError(msg)

        latent_tensor_shape = tuple(latent.shape)
        if len(latent_tensor_shape) not in (4, 5) or len(latent.source_shape) != len(latent_tensor_shape):
            msg = (
                f"Attempted to read 'input_latent' on '{self.name}'. Failed with latent shape {latent_tensor_shape} "
                f"and source_shape {latent.source_shape} because it must be a 4-D image or 5-D video latent "
                "whose source_shape has the same number of dimensions."
            )
            raise ValueError(msg)

        return latent

    def _get_mask_artifact(self) -> ImageUrlArtifact | VideoUrlArtifact:
        artifact = self.get_parameter_value("mask")
        if artifact is None:
            msg = (
                f"Attempted to read 'mask' on '{self.name}'. Failed because no mask image or video is connected."
            )
            raise ValueError(msg)
        if not isinstance(artifact, (ImageUrlArtifact, VideoUrlArtifact)):
            msg = (
                f"Attempted to read 'mask' on '{self.name}'. Failed because it is a "
                f"{type(artifact).__name__}, not an ImageUrlArtifact or VideoUrlArtifact."
            )
            raise ValueError(msg)

        return artifact

    def _get_mask(self) -> PILImage.Image:
        mask_artifact = self._get_mask_artifact()
        if not isinstance(mask_artifact, ImageUrlArtifact):
            raise ValueError(
                f"Attempted to load image mask on '{self.name}'. Failed because the input is a video mask."
            )
        image_artifact = load_image_from_url_artifact(mask_artifact)
        mask_image = image_artifact_to_pil(image_artifact)
        return self._transform_mask_frame(mask_image)

    def _get_mask_frames(self, video_artifact: VideoUrlArtifact, source_latent: LatentArtifact) -> list[PILImage.Image]:
        frames = load_video_frames_from_url_artifact(video_artifact)
        if not frames:
            raise ValueError(
                f"Attempted to decode video mask on '{self.name}'. Failed because the video contained no frames."
            )
        mask_frames = [self._transform_mask_frame(frame) for frame in frames]
        source_shape = source_latent.source_shape
        return [frame.resize((source_shape[-1], source_shape[-2])) for frame in mask_frames]

    def _transform_mask_frame(self, frame: PILImage.Image) -> PILImage.Image:
        mask_image = extract_channel_from_image(frame, self.get_parameter_value("channel"))
        return apply_mask_transformations(
            mask_image,
            invert=self.get_parameter_value("invert_mask"),
            grow_shrink=self.get_parameter_value("grow_shrink"),
            blur_radius=self.get_parameter_value("blur_mask"),
        )
