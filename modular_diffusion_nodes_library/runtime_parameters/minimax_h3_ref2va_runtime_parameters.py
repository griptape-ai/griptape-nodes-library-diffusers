from __future__ import annotations

import logging
from typing import ClassVar, cast

from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMessage
from griptape_nodes.exe_types.node_types import BaseNode

from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_layout import (
    AudioConditioningConfig,
    FlexibleImageConfig,
    MediaGenConditioningConfig,
    VideoConditioningConfig,
)
from modular_diffusion_nodes_library.runtime_parameters.conditioning_runtime_parameter import (
    MediaGenConditioningRuntimeParameter,
)
from modular_diffusion_nodes_library.runtime_parameters.runtime_parameters import (
    DiffusionPipelineRuntimeParameters,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import ConditioningMode
from modular_diffusion_nodes_library.utils.minimax_h3_ref2va_utils import (
    get_reference_audio_duration_seconds,
    get_reference_video_duration_seconds,
    plan_reference_audio_trim,
    plan_reference_video_trim,
)

logger = logging.getLogger("diffusers_nodes_library")


class MiniMaxH3Ref2VAPipelineRuntimeParameters(DiffusionPipelineRuntimeParameters):
    """Runtime surface for MiniMax-H3 ref2va image, video and audio references."""

    CONDITIONING_CONFIG: ClassVar[MediaGenConditioningConfig | None] = MediaGenConditioningConfig(
        image=FlexibleImageConfig(min_count=1, max_count=9, expose_strength=False, expose_frame_index=False),
        video=VideoConditioningConfig(
            expose_strength=False,
            expose_frame_index=False,
            expose_retain_audio_track=True,
        ),
        audio=AudioConditioningConfig(min_count=1, max_count=3),
        default_mode=ConditioningMode.IMAGE,
    )

    def __init__(self, node: BaseNode):
        super().__init__(node)
        self._references_param = MediaGenConditioningRuntimeParameter(
            node,
            param_name="reference_media",
            multiple=True,
            # One image node, three single-clip video nodes and one audio node.
            max_count=5,
            output_key="references",
            accepted_modes=(ConditioningMode.IMAGE, ConditioningMode.VIDEO, ConditioningMode.AUDIO),
            tooltip="Image, video and audio references for MiniMax-H3 ref2va generation.",
            badge_title="References",
            badge_message=(
                "Connect one image-mode **Set Reference Media** node with up to 9 images, up to three "
                "video-mode nodes (one clip per node), and an audio-mode node with up to 3 clips. Use at most "
                "12 references in total, and at least one image or video: audio cannot be used on its own.\n\n"
                "Each video and each audio clip must be at least 2 seconds. All videos together, and all audio "
                "clips together, are limited to 15 seconds; longer sets are trimmed from the end. **Retain Audio Track** "
                "keeps a video's soundtrack paired with its video reference. Standalone audio clips remain separate "
                "references.\n\n"
                "In your prompt, refer to images as `<Picture i>`, videos as `<Video k>` and audio clips as "
                "`<Audio j>`."
            ),
        )
        self._duration_warning = ParameterMessage(
            name="ref2va_duration_warning",
            variant="warning",
            title="Reference Video Duration",
            value="",
            hide=True,
        )
        self._audio_duration_warning = ParameterMessage(
            name="ref2va_audio_duration_warning",
            variant="warning",
            title="Reference Audio Duration",
            value="",
            hide=True,
        )

    def _add_input_parameters(self) -> None:
        self._node.add_node_element(self._duration_warning)
        self._node.add_node_element(self._audio_duration_warning)
        self._node.add_parameter(
            Parameter(
                name="prompt",
                default_value="",
                type="str",
                tooltip=(
                    "The prompt to guide generation. Refer to image references as `<Picture i>`, video "
                    "references as `<Video k>` and audio references as `<Audio j>`."
                ),
            )
        )
        self._references_param.add_input_parameters()
        reference_image_short_edge_param = Parameter(
            name="reference_image_short_edge",
            default_value=2048,
            type="int",
            tooltip="The size, in pixels, used to prepare image references.",
        )
        reference_image_short_edge_param.set_badge(
            variant="help",
            title="Reference image encode size",
            message=(
                "Sets the target short edge to which the pipeline resizes each still-image reference before "
                "encoding it. The default is 2048, matching Diffusers. Since references are re-encoded at every "
                "denoising stage, this can make generation slower. A good starting point is your reference image's "
                "shorter side: try 512 for a 512 px image or 1024 for a 1024 px image. Lower values can speed up "
                "generation but may lose fine detail."
            ),
        )
        self._node.add_parameter(reference_image_short_edge_param)

    def _remove_input_parameters(self) -> None:
        self._references_param.remove_input_parameters()
        self._node.remove_parameter_element_by_name("prompt")
        self._node.remove_parameter_element_by_name("reference_image_short_edge")
        self._node.remove_parameter_element_by_name("ref2va_duration_warning")
        self._node.remove_parameter_element_by_name("ref2va_audio_duration_warning")

    def on_incoming_connection_added(self, param_name: str) -> None:
        self._references_param.on_incoming_connection_added(param_name)

    def on_incoming_connection_removed(self, param_name: str) -> None:
        self._references_param.on_incoming_connection_removed(param_name)

    def _get_pipe_kwargs(self) -> dict:
        return {
            "prompt": self._node.get_parameter_value("prompt"),
            "reference_image_short_edge": self._node.get_parameter_value("reference_image_short_edge"),
            **self._references_param.get_pipe_kwargs(),
        }

    @staticmethod
    def _set_duration_warning(warning: ParameterMessage, message: str | None) -> None:
        if message:
            warning.value = message
            warning.hide = False
        else:
            warning.value = ""
            warning.hide = True

    def validate_before_node_run(self) -> list[Exception] | None:
        errors = super().validate_before_node_run() or []
        reference_image_short_edge = self._node.get_parameter_value("reference_image_short_edge")
        if (
            not isinstance(reference_image_short_edge, int)
            or isinstance(reference_image_short_edge, bool)
            or reference_image_short_edge <= 0
        ):
            errors.append(
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va settings on '{self._node.name}'. "
                    f"Failed with reference_image_short_edge={reference_image_short_edge!r} because it must be a "
                    "positive integer."
                )
            )
        return errors or None

    def validate_in_execution_environment(self) -> list[Exception] | None:
        errors = super().validate_in_execution_environment() or []
        conditioning_errors = self._references_param.validate_in_execution_environment()
        if conditioning_errors:
            errors.extend(conditioning_errors)

        self._set_duration_warning(self._duration_warning, None)
        self._set_duration_warning(self._audio_duration_warning, None)
        if errors:
            return errors

        payloads = self._references_param.get_payloads()
        if not payloads:
            return [
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va references on '{self._node.name}'. "
                    "Failed because at least one image or video reference is required."
                )
            ]

        image_count = sum(len(payload.entries) for payload in payloads if payload.mode is ConditioningMode.IMAGE)
        video_entries = [
            entry for payload in payloads if payload.mode is ConditioningMode.VIDEO for entry in payload.entries
        ]
        audio_entries = [
            entry for payload in payloads if payload.mode is ConditioningMode.AUDIO for entry in payload.entries
        ]
        total_count = image_count + len(video_entries) + len(audio_entries)
        if image_count > 9:
            return [
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va references on '{self._node.name}'. "
                    f"Failed because {image_count} images exceed the limit of 9."
                )
            ]
        if len(video_entries) > 3:
            return [
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va references on '{self._node.name}'. "
                    f"Failed because {len(video_entries)} videos exceed the limit of 3."
                )
            ]
        if len(audio_entries) > 3:
            return [
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va references on '{self._node.name}'. "
                    f"Failed because {len(audio_entries)} audio clips exceed the limit of 3."
                )
            ]
        if total_count > 12:
            return [
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va references on '{self._node.name}'. "
                    f"Failed because {total_count} references ({image_count} images, {len(video_entries)} videos, "
                    f"{len(audio_entries)} audio clips) exceed the limit of 12 in total."
                )
            ]
        if image_count + len(video_entries) == 0 and audio_entries:
            return [
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va references on '{self._node.name}'. "
                    f"Failed because {len(audio_entries)} audio clips have no accompanying image or video "
                    "reference; audio references cannot be used on their own."
                )
            ]
        if total_count == 0:
            return [
                ValueError(
                    f"Attempted to validate MiniMax-H3 ref2va references on '{self._node.name}'. "
                    "Failed because at least one image or video reference is required."
                )
            ]

        video_durations: list[float] = []
        for entry in video_entries:
            video_artifact = cast(VideoUrlArtifact, entry.artifact)
            video_durations.append(get_reference_video_duration_seconds(video_artifact))
        try:
            video_trim_plan = plan_reference_video_trim(video_durations)
        except ValueError as error:
            return [error]

        audio_durations: list[float] = []
        for entry in audio_entries:
            audio_artifact = cast(AudioUrlArtifact, entry.artifact)
            try:
                audio_durations.append(get_reference_audio_duration_seconds(audio_artifact))
            except ValueError as error:
                return [error]
        try:
            audio_trim_plan = plan_reference_audio_trim(audio_durations)
        except ValueError as error:
            return [error]

        self._set_duration_warning(self._duration_warning, video_trim_plan.warning_message)
        if video_trim_plan.warning_message:
            logger.warning("%s: %s", self._node.name, video_trim_plan.warning_message)
        self._set_duration_warning(self._audio_duration_warning, audio_trim_plan.warning_message)
        if audio_trim_plan.warning_message:
            logger.warning("%s: %s", self._node.name, audio_trim_plan.warning_message)
        return None
