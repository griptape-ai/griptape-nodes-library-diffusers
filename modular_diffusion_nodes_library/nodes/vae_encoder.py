from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from griptape.artifacts import ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMessage, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode

from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import (
    DiffusionPipelineArtifact,
    normalize_diffusion_pipeline_value,
)
from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_factory import create_driver, get_driver_spec
from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_types import (
    GeneratorState,
    ImageMedia,
    VideoMedia,
)
from modular_diffusion_nodes_library.mixins.parameter_removal_mixin import ParameterRemovalMixin
from modular_diffusion_nodes_library.mixins.success_failure_execution_mixin import SuccessFailureExecutionMixin
from modular_diffusion_nodes_library.parameters.pipeline_parameters import ModularDiffusionPipelineParameters
from modular_diffusion_nodes_library.utils.config_utils import get_config_value
from modular_diffusion_nodes_library.utils.dimension_alignment import DimensionAlignmentStatus, snap_dimensions
from modular_diffusion_nodes_library.utils.image_utils import load_image_from_url_artifact
from modular_diffusion_nodes_library.utils.pillow_utils import image_artifact_to_pil
from modular_diffusion_nodes_library.utils.pipeline_utils import cleanup_memory_caches
from modular_diffusion_nodes_library.utils.video_utils import load_video_media_from_url_artifact

if TYPE_CHECKING:
    from PIL.Image import Image  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")

_INPUT_TYPE_BY_PARAMETER = {"input_image": "image", "input_video": "video"}
_STALE_INPUT_BY_ADDED_PARAMETER = {"input_image": "input_video", "input_video": "input_image"}


class VaeEncodeNode(ParameterRemovalMixin, SuccessFailureExecutionMixin, SuccessFailureNode):
    def __init__(self, **kwargs) -> None:
        self._initializing = True
        self._current_input_type = "image"
        super().__init__(**kwargs)

        self.pipe_params = ModularDiffusionPipelineParameters(self)
        self.pipe_params.add_input_parameters()

        self.add_parameter(
            Parameter(
                name="input_image",
                input_types=["ImageArtifact", "ImageUrlArtifact"],
                type="ImageArtifact",
                tooltip="Input image to encode into VAE latent space.",
                allowed_modes={ParameterMode.INPUT},
                user_defined=True,
            )
        )
        self.add_parameter(
            Parameter(
                name="output_latent",
                output_type="LatentArtifact",
                tooltip="Encoded latent tensor from the pipeline VAE.",
                allowed_modes={ParameterMode.OUTPUT},
                serializable=False,
            )
        )
        self._dimensionality_warning = ParameterMessage(
            name="dimensionality_warning",
            variant="warning",
            title="Dimensionality Warnings",
            value="",
            hide=True,
        )
        self.add_node_element(self._dimensionality_warning)
        self._initializing = False
        self._create_status_parameters()

    def add_parameter(self, param: Parameter) -> None:
        """Add a parameter to the node.

        Input parameters can only be added during initialisation.
        Input media parameters (input_image, input_video) may be swapped dynamically
        based on the pipeline driver's produces_video property.
        """
        if self._initializing:
            return super().add_parameter(param)

        is_input_media_param = param.name in {"input_image", "input_video"}
        if not is_input_media_param:
            return

        if self.does_name_exist(param.name):
            return
        param.user_defined = True
        super().add_parameter(param)
        self._drop_stale_input_after_add(param.name)
        self._move_input_media_above_output(param.name)

    def _drop_stale_input_after_add(self, added_name: str) -> None:
        """Keep a single input type when a saved workflow re-adds one without restoring ``pipeline``."""
        stale_name = _STALE_INPUT_BY_ADDED_PARAMETER[added_name]
        # `initial_setup=True` removes locally, without dropping connections, because loading must not
        # edit the graph. That is safe because this only finds something to remove on load: a runtime
        # swap in `_update_input_parameter` removes the old input (and its connections) before adding
        # the new one, so nothing stale is left. A stale input found on load has no loaded connections.
        with self.removing_locally_while_loading(initial_setup=True):
            if self.does_name_exist(stale_name):
                self.remove_parameter_element_by_name(stale_name)
        self._current_input_type = _INPUT_TYPE_BY_PARAMETER[added_name]

    def _move_input_media_above_output(self, media_name: str) -> None:
        """Put the input media where ``input_image`` sits after ``__init__``, above the output latent."""
        all_params = [element.name for element in self.root_ui_element.children]
        all_params.remove(media_name)
        all_params.insert(all_params.index("output_latent"), media_name)
        self.reorder_elements(all_params)

    def set_parameter_value(
        self,
        param_name: str,
        value: Any,
        *,
        initial_setup: bool = False,
        emit_change: bool = True,
        skip_before_value_set: bool = False,
    ) -> None:
        parameter = self.get_parameter_by_name(param_name)
        if parameter is None:
            return

        if parameter.name == "pipeline":
            value = normalize_diffusion_pipeline_value(
                value,
                node_name=self.name,
                raise_on_invalid=True,
            )

        super().set_parameter_value(
            param_name,
            value,
            initial_setup=initial_setup,
            emit_change=emit_change,
            skip_before_value_set=skip_before_value_set,
        )

        self.pipe_params.after_value_set(parameter, value)
        self.pipe_params.runtime_parameters.after_value_set(parameter, value)

        if param_name == "pipeline":
            # Loading only connects parameters the saved node had, and it had none of the ones being swapped out.
            with self.removing_locally_while_loading(initial_setup=initial_setup):
                self._update_input_parameter()

        fires_reactively = param_name in ("pipeline", "input_image", "input_video")
        if initial_setup and fires_reactively:
            self.after_value_set(parameter, value)

    def _update_input_parameter(self) -> None:
        # The declared spec rather than the driver class: this runs on the orchestrator, where
        # importing a driver would pull in the execution environment.
        driver_spec = get_driver_spec(self.pipe_params.get_pipeline_class())
        if driver_spec is None:
            return

        if driver_spec.produces_video:
            new_input_type = "video"
        else:
            new_input_type = "image"

        if new_input_type == self._current_input_type:
            return

        if new_input_type == "video":
            self.remove_parameter_element_by_name("input_image")
            self.add_parameter(
                Parameter(
                    name="input_video",
                    input_types=["VideoArtifact", "VideoUrlArtifact"],
                    type="VideoUrlArtifact",
                    tooltip="Input video to encode into VAE latent space.",
                    allowed_modes={ParameterMode.INPUT},
                    user_defined=True,
                )
            )
        else:
            self.remove_parameter_element_by_name("input_video")
            self.add_parameter(
                Parameter(
                    name="input_image",
                    input_types=["ImageArtifact", "ImageUrlArtifact"],
                    type="ImageArtifact",
                    tooltip="Input image to encode into VAE latent space.",
                    allowed_modes={ParameterMode.INPUT},
                    user_defined=True,
                )
            )

        self._current_input_type = new_input_type

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if parameter.name in ("pipeline", "input_image", "input_video"):
            self._update_compatibility_message(build_if_needed=False)

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []

        pipeline_errors = self.pipe_params.validate_before_node_run()
        if pipeline_errors is not None:
            errors.extend(pipeline_errors)

        if self._current_input_type == "video":
            if self.get_parameter_value("input_video") is None:
                errors.append(ValueError("Missing required 'input_video' input."))
        elif self.get_parameter_value("input_image") is None:
            errors.append(ValueError("Missing required 'input_image' input."))

        return errors or None

    def validate_in_execution_environment(self) -> list[Exception] | None:
        """Check the requested dimensions against the real pipeline.

        `_update_compatibility_message` builds the pipeline to read its alignment requirements, so it
        belongs in the process that holds the execution environment -- on the orchestrator it would
        either fail to import diffusers or load a second multi-gigabyte copy of the model. When
        auto-resize is on, the node adjusts at run time instead of refusing here.
        """
        media = "input_video" if self._current_input_type == "video" else "input_image"
        if self.get_parameter_value(media) is None:
            return None

        dimension_result = self._update_compatibility_message(build_if_needed=True)
        auto_resize = get_config_value("modular_diffusion_library.enable_auto_resize")
        if (
            dimension_result is not None
            and not auto_resize
            and dimension_result.status is DimensionAlignmentStatus.INVALID
            and dimension_result.message
        ):
            return [ValueError(dimension_result.message)]
        return None

    def process(self) -> AsyncResult:
        self._clear_execution_status()
        yield lambda: self._run_with_status(
            self._encode,
            success_msg="Encoded successfully.",
            failure_log="VAE encode failed",
            logger=logger,
            on_error=cleanup_memory_caches,
        )

    def _encode(self) -> None:
        if self._current_input_type == "video":
            self.convert_video_to_latent()
        else:
            self.convert_image_to_latent()
        cleanup_memory_caches()

    def convert_image_to_latent(self) -> None:
        from PIL.Image import Resampling

        pipe = self.pipe_params.get_pipeline()
        image = self.get_input_image()

        latents_pipeline_driver = create_driver(pipe, self.pipe_params.get_pipeline_class())

        result = snap_dimensions(latents_pipeline_driver, image.height, image.width)
        if result.message:
            logger.warning(result.message)
        if result.status is DimensionAlignmentStatus.INVALID:
            image = image.resize((result.width, result.height), Resampling.LANCZOS)

        image_tensor = pipe.image_processor.preprocess(image)
        if isinstance(image_tensor, (list, tuple)):
            image_tensor = image_tensor[0]
        source_shape = tuple(image_tensor.shape)
        generator_state = GeneratorState.from_seed(42)
        latent_artifact = latents_pipeline_driver.encode_media(
            ImageMedia(image=image, source_shape=source_shape), generator_state
        )
        self.set_parameter_value("output_latent", latent_artifact)
        self.parameter_output_values["output_latent"] = latent_artifact

    def convert_video_to_latent(self) -> None:
        pipe = self.pipe_params.get_pipeline()
        pipeline_class = self.pipe_params.get_pipeline_class()

        latents_pipeline_driver = create_driver(pipe, pipeline_class)

        video_artifact = self.get_parameter_value("input_video")
        if video_artifact is None:
            msg = "Attempted to encode video. Failed with data input_video=None because input video was missing."
            raise ValueError(msg)

        media = load_video_media_from_url_artifact(video_artifact)
        if not media.frames:
            msg = "Attempted to encode video. Failed because no frames could be loaded from the input video."
            raise ValueError(msg)

        # TODO: Video frames should be resampled to the model's fps (`latents_pipeline_driver.video_fps`) before
        # validation and encoding, so the frame count and duration checks apply to the frames the model sees.
        # Decide what happens to the audio when the video is resampled.
        model_fps = latents_pipeline_driver.video_fps
        if media.fps is not None and media.fps != model_fps:
            logger.warning(
                "%s: Attempted to encode video. Source frame rate does not match the model, so frames are encoded "
                "without resampling. Source is %s fps and the model runs at %s fps.",
                self.name,
                media.fps,
                model_fps,
            )
        frames_rgb = [frame.convert("RGB") for frame in media.frames]
        h, w = frames_rgb[0].height, frames_rgb[0].width
        num_frames = len(frames_rgb)

        result = snap_dimensions(latents_pipeline_driver, h, w, num_frames)
        if result.message:
            logger.warning(result.message)
        if result.status is DimensionAlignmentStatus.INVALID:
            frames_rgb = [frame.resize((result.width, result.height)) for frame in frames_rgb]
            h, w = result.height, result.width

        source_shape = (1, 3, num_frames, h, w)

        generator_state = GeneratorState.from_seed(42)
        latent_artifact = latents_pipeline_driver.encode_media(
            VideoMedia(
                frames=frames_rgb,
                source_shape=source_shape,
                audio=media.audio,
                audio_sample_rate=media.audio_sample_rate,
                fps=media.fps,
            ),
            generator_state,
        )
        self.set_parameter_value("output_latent", latent_artifact)
        self.parameter_output_values["output_latent"] = latent_artifact

    def get_input_image(self) -> Image:
        image_artifact = self.get_parameter_value("input_image")
        if image_artifact is None:
            msg = "Attempted to encode image. Failed with data input_image=None because input image was missing."
            raise ValueError(msg)

        if isinstance(image_artifact, ImageUrlArtifact):
            image_artifact = load_image_from_url_artifact(image_artifact)

        return image_artifact_to_pil(image_artifact)

    def _update_compatibility_message(self, *, build_if_needed: bool = False):
        pipeline_value = self.get_parameter_value("pipeline")
        if pipeline_value is None or not isinstance(pipeline_value, DiffusionPipelineArtifact):
            self._set_compatibility_message(None)
            return None

        pipeline_class = self.pipe_params.get_pipeline_class()
        if get_driver_spec(pipeline_class) is None:
            self._set_compatibility_message(None)
            return None

        # `build_if_needed` is really "I am in the execution environment": True comes only from
        # `validate_in_execution_environment`, and everything past this point reaches diffusers. A
        # resident pipeline is the proxy, `local_objects` being process-local, so a miss means either no
        # pipeline or the wrong process.
        if not build_if_needed:
            if (
                not pipeline_value.config_hash
                or self.local_objects.get(self.local_objects.key_for(pipeline_value.config_hash)) is None
            ):
                self._set_compatibility_message(None)
                return None

        if self._current_input_type == "video":
            video_artifact = self.get_parameter_value("input_video")
            if video_artifact is None:
                self._set_compatibility_message(None)
                return None

            media = load_video_media_from_url_artifact(video_artifact)
            if not media.frames:
                self._set_compatibility_message(None)
                return None

            height = media.frames[0].height
            width = media.frames[0].width
            pipe = self.pipe_params.get_pipeline()
            driver = create_driver(pipe, pipeline_class)
            result = snap_dimensions(driver, height, width, len(media.frames))
            self._set_compatibility_message(result.message)
            return result

        if self.get_parameter_value("input_image") is None:
            self._set_compatibility_message(None)
            return None

        image = self.get_input_image()
        pipe = self.pipe_params.get_pipeline()
        driver = create_driver(pipe, pipeline_class)
        result = snap_dimensions(driver, image.height, image.width)
        self._set_compatibility_message(result.message)
        return result

    def _set_compatibility_message(self, message_str: str | None) -> None:
        if message_str:
            self._dimensionality_warning.value = message_str
            self._dimensionality_warning.hide = False
        else:
            self._dimensionality_warning.value = ""
            self._dimensionality_warning.hide = True
