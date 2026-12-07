"""Run a standalone model to convert compatible latents into media without requiring a pipeline.

The LTX-2.5 diffusion decoder is currently supported. Additional standalone decoder models, including non-diffusion
models, can be added here.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import AsyncResult, SuccessFailureNode
from griptape_nodes.exe_types.param_components.seed_parameter import SeedParameter
from griptape_nodes.files.project_file import ProjectFileDestination
from griptape_nodes.retained_mode.events.parameter_events import RemoveParameterFromNodeRequest
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes
from griptape_nodes.traits.options import Options

from modular_diffusion_nodes_library.artifact_utils.float_media_artifact import FloatMediaArtifact
from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
from modular_diffusion_nodes_library.mixins.success_failure_execution_mixin import SuccessFailureExecutionMixin
from modular_diffusion_nodes_library.parameters.latent_to_media_parameters import (
    LATENT_TO_MEDIA_TYPE_MAP,
    BaseLatentToMediaParameters,
    create_latent_to_media_parameters,
)
from modular_diffusion_nodes_library.utils.pillow_utils import pil_to_image_artifact

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

logger = logging.getLogger("modular_diffusers_nodes_library")


class LatentToMediaNode(SuccessFailureExecutionMixin, SuccessFailureNode):
    _COMMON_PARAMETERS = {"provider", "input_latent", "randomize_seed", "seed", "enable_raw_output", "Status"}

    def __init__(self, **kwargs) -> None:
        self._initializing = True
        self.decoder_params: BaseLatentToMediaParameters | None = None
        self._current_media_type: str | None = None
        self._seed_parameter: SeedParameter | None = None
        super().__init__(**kwargs)

        self.add_parameter(
            Parameter(
                name="provider",
                default_value="LTX-2.5",
                type="str",
                traits={Options(choices=list(LATENT_TO_MEDIA_TYPE_MAP.keys()))},
                tooltip="Select the model family used to turn latents into media.",
                allowed_modes={ParameterMode.PROPERTY},
            )
        )
        self.decoder_params = create_latent_to_media_parameters(self.get_parameter_value("provider"), self)
        self.decoder_params.add_parameters()

        self.add_parameter(
            Parameter(
                name="input_latent",
                input_types=["LatentArtifact"],
                type="LatentArtifact",
                tooltip="Video or image latent tensor to convert to media with the selected model.",
                allowed_modes={ParameterMode.INPUT},
                user_defined=True,
            )
        )
        self._seed_parameter = SeedParameter(self)
        self._seed_parameter.add_input_parameters()
        seed_parameter = self.get_parameter_by_name("seed")
        if seed_parameter is not None:
            seed_parameter.default_value = 0
        raw_output_parameter = Parameter(
            name="enable_raw_output",
            default_value=False,
            type="bool",
            tooltip=(
                "Expose decoder NumPy output as output_raw_media. Values are unmodified by this node; "
                "range and color-space interpretation depend on the decoder model."
            ),
            allowed_modes={ParameterMode.PROPERTY},
            user_defined=True,
        )
        raw_output_parameter.set_badge(
            variant="help",
            title="Raw media output",
            message=(
                "output_raw_media contains the decoder's floating-point RGB output, unchanged by this node. "
                "The value range and color-space interpretation are not standardized and depend on the decoder model. "
                "The regular image/video output is a separate clipped preview."
            ),
        )
        self.add_parameter(raw_output_parameter)
        self._update_output_parameters()
        self._initializing = False
        self._create_status_parameters()
        self._reorder_parameters()

    def add_parameter(self, param: Parameter) -> None:
        if not self._initializing and (
            self.decoder_params is None or param.name not in self.decoder_params._DYNAMIC_PARAMETERS
        ):
            return
        if param.name in {"output_image", "output_video", "output_raw_media", "enable_raw_output", "fps"}:
            param.user_defined = True
        if not self.does_name_exist(param.name):
            super().add_parameter(param)

    def remove_parameter_element_by_name(self, element_name: str) -> None:
        if self.get_element_by_name_and_type(element_name):
            GriptapeNodes.handle_request(
                RemoveParameterFromNodeRequest(parameter_name=element_name, node_name=self.name)
            )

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

        if param_name == "provider":
            current_provider = self.get_parameter_value("provider")
            provider_changed = current_provider != value
        else:
            provider_changed = False

        if param_name == "enable_raw_output":
            raw_output_changed = self.get_parameter_value("enable_raw_output") != value
        else:
            raw_output_changed = False

        super().set_parameter_value(
            param_name,
            value,
            initial_setup=initial_setup,
            emit_change=emit_change,
            skip_before_value_set=skip_before_value_set,
        )

        if raw_output_changed:
            self._update_output_parameters()
            self._reorder_parameters()

        if provider_changed:
            if self.decoder_params is not None:
                self.decoder_params.remove_parameters()
            self.decoder_params = create_latent_to_media_parameters(value, self)
            self.decoder_params.add_parameters()
            self._update_output_parameters()
            self._reorder_parameters()

    def _update_output_parameters(self) -> None:
        if self.decoder_params is None:
            return

        spec = self.decoder_params.spec
        raw_output = bool(self.get_parameter_value("enable_raw_output"))
        media_type_changed = spec.media_type != self._current_media_type
        raw_output_changed = raw_output != getattr(self, "_current_raw_output", None)
        if not media_type_changed and not raw_output_changed:
            return

        if media_type_changed:
            if self._current_media_type == "video":
                self.remove_parameter_element_by_name("output_video")
                self.remove_parameter_element_by_name("fps")
            elif self._current_media_type == "image":
                self.remove_parameter_element_by_name("output_image")

            if spec.media_type == "video":
                self.add_parameter(
                    Parameter(
                        name="fps",
                        default_value=spec.fps,
                        type="int",
                        tooltip="Frames per second for the decoded video.",
                        allowed_modes={ParameterMode.PROPERTY},
                        user_defined=True,
                        ui_options={"min": 1, "max": 120},
                    )
                )
                self.add_parameter(
                    Parameter(
                        name="output_video",
                        output_type="VideoUrlArtifact",
                        tooltip="Decoded video from the latent tensor.",
                        allowed_modes={ParameterMode.OUTPUT},
                        user_defined=True,
                    )
                )
            else:
                self.add_parameter(
                    Parameter(
                        name="output_image",
                        output_type="ImageUrlArtifact",
                        tooltip="Decoded image from the latent tensor.",
                        allowed_modes={ParameterMode.OUTPUT},
                        user_defined=True,
                    )
                )
            self._current_media_type = spec.media_type

        if raw_output:
            if raw_output_changed or not self.get_element_by_name_and_type("output_raw_media"):
                self.add_parameter(
                    Parameter(
                        name="output_raw_media",
                        type="FloatMediaArtifact",
                        output_type="FloatMediaArtifact",
                        tooltip=(
                            "Unmodified floating-point RGB output from the decoder's NumPy path. "
                            "Range and color-space interpretation depend on the decoder model."
                        ),
                        allowed_modes={ParameterMode.OUTPUT},
                        user_defined=True,
                        serializable=False,
                        hide_property=True,
                    )
                )
        elif raw_output_changed:
            self.remove_parameter_element_by_name("output_raw_media")

        self._current_raw_output = raw_output

    def _reorder_parameters(self) -> None:
        parameter_names = [element.name for element in self.root_ui_element.children]
        if "input_latent" in parameter_names:
            parameter_names.remove("input_latent")
            parameter_names.insert(0, "input_latent")
        tail = [
            name for name in ("output_image", "output_video", "output_raw_media", "Status") if name in parameter_names
        ]
        for name in tail:
            parameter_names.remove(name)
        if "fps" in parameter_names and ("output_video" in tail or "output_raw_media" in tail):
            parameter_names.remove("fps")
            parameter_names.append("fps")
        parameter_names.extend(tail)
        self.reorder_elements(parameter_names)

    def validate_before_node_run(self) -> list[Exception] | None:
        errors: list[Exception] = []

        if self.decoder_params is None:
            errors.append(RuntimeError("Convert Latent to Media parameters are not initialized."))
        else:
            parameter_errors = self.decoder_params.validate_before_node_run()
            if parameter_errors:
                errors.extend(parameter_errors)

            if self.decoder_params.spec.media_type == "video":
                fps = self.get_parameter_value("fps")
                try:
                    fps_int = int(fps)
                    if fps_int <= 0:
                        errors.append(ValueError(f"FPS must be positive, got {fps_int}."))
                except (TypeError, ValueError):
                    errors.append(ValueError(f"FPS must be an integer, got {fps!r}."))

        return errors or None

    def validate_in_execution_environment(self) -> list[Exception] | None:
        """Check the incoming latent.

        The latent is held by the process that produced it, so reading it anywhere else raises -- which
        means even asking whether it is connected has to happen here rather than on the orchestrator.
        """
        errors: list[Exception] = []

        latent = self.get_parameter_value("input_latent")
        if latent is None:
            errors.append(ValueError("Missing required 'input_latent' input."))
        elif not isinstance(latent, LatentArtifact):
            errors.append(ValueError("'input_latent' must be a LatentArtifact."))
        elif self.decoder_params is not None:
            expected_rank = 5 if self.decoder_params.spec.media_type == "video" else 4
            if len(latent.shape) != expected_rank:
                media_label = self.decoder_params.spec.media_type
                errors.append(
                    ValueError(
                        f"'input_latent' must be a {expected_rank}-D {media_label} latent, got shape {latent.shape}."
                    )
                )

        return errors or None

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        super().after_value_set(parameter, value)
        if self._seed_parameter is not None:
            self._seed_parameter.after_value_set(parameter, value)

    def preprocess(self) -> None:
        if self._seed_parameter is not None:
            self._seed_parameter.preprocess()

    def process(self) -> AsyncResult:
        self.preprocess()
        self._clear_execution_status()
        yield lambda: self._run_with_status(
            self._decode,
            success_msg="Decoded successfully.",
            failure_log="Convert Latent to Media failed",
            logger=logger,
        )

    def _decode(self) -> None:
        import numpy as np
        from PIL import Image

        decoder_params = self.decoder_params
        if decoder_params is None:
            raise RuntimeError(f"{self.name}: Convert Latent to Media parameters are not initialized.")

        seed_parameter = self._seed_parameter
        if seed_parameter is None:
            raise RuntimeError(f"{self.name}: seed parameter is not initialized.")

        latent: LatentArtifact = self.get_parameter_value("input_latent")
        if not isinstance(latent, LatentArtifact):
            raise ValueError(f"{self.name}: required 'input_latent' is not a LatentArtifact.")
        raw_output = bool(self.get_parameter_value("enable_raw_output"))
        output_type = "np" if raw_output else "pil"
        decoded = decoder_params.decode(
            latent,
            seed=seed_parameter.get_seed(),
            output_type=output_type,
        )
        display_output: list[Image.Image] | np.ndarray
        if raw_output:
            if not isinstance(decoded, np.ndarray):
                raise TypeError(f"Decoder returned {type(decoded).__name__}; expected a NumPy array in raw mode.")
            self._publish_raw(decoded)
            display_output = np.clip(decoded, 0.0, 1.0)
        else:
            if not isinstance(decoded, list) or not decoded:
                raise TypeError(f"Decoder returned {type(decoded).__name__}; expected PIL images in normal mode.")
            if decoder_params.spec.media_type == "video":
                first_output = decoded[0]
                if isinstance(first_output, list):
                    video_frames = first_output
                elif isinstance(first_output, Image.Image):
                    video_frames = [frame for frame in decoded if isinstance(frame, Image.Image)]
                else:
                    raise TypeError("Decoder returned invalid PIL video frames in normal mode.")
                if not video_frames or not isinstance(video_frames[0], Image.Image):
                    raise TypeError("Decoder returned invalid PIL video frames in normal mode.")
                display_output = video_frames
            else:
                images = [image for image in decoded if isinstance(image, Image.Image)]
                if len(images) != len(decoded) or not images:
                    raise TypeError("Decoder returned invalid PIL image output in normal mode.")
                display_output = images

        if decoder_params.spec.media_type == "video":
            self._publish_video(display_output)
        else:
            self._publish_image(display_output)

    def _get_video_fps(self) -> int:
        if self.decoder_params is None:
            raise RuntimeError(f"{self.name}: Convert Latent to Media parameters are not initialized.")

        fps = self.get_parameter_value("fps") or self.decoder_params.spec.fps
        if fps is None:
            raise RuntimeError(f"{self.name}: video decoder FPS is not configured.")
        return int(fps)

    def _publish_raw(self, decoded: np.ndarray) -> None:
        decoder_params = self.decoder_params
        if decoder_params is None:
            raise RuntimeError(f"{self.name}: Convert Latent to Media parameters are not initialized.")
        if decoded.shape[-1] != 3:
            raise ValueError(f"Decoder returned invalid raw RGB media with shape {decoded.shape}.")
        meta = {}
        if decoder_params.spec.media_type == "video":
            if decoded.ndim != 5 or decoded.shape[0] != 1:
                raise ValueError(f"Decoder returned invalid raw video frames with shape {decoded.shape}.")
            meta["fps"] = self._get_video_fps()
            media = decoded[0]
        else:
            if decoded.ndim != 4 or decoded.shape[0] != 1:
                raise ValueError(f"Decoder returned invalid raw image data with shape {decoded.shape}.")
            media = decoded[0]
        raw_media = FloatMediaArtifact(media, meta=meta)
        self.set_parameter_value("output_raw_media", raw_media)
        self.parameter_output_values["output_raw_media"] = raw_media

    def _publish_video(self, decoded: list[Image.Image] | np.ndarray) -> None:
        import numpy as np
        from diffusers.utils.export_utils import encode_video  # type: ignore[reportMissingImports]

        if isinstance(decoded, list):
            frames = np.stack([np.asarray(frame.convert("RGB")) for frame in decoded])
        else:
            frames = decoded[0] if decoded.ndim == 5 else decoded
            if frames.dtype != np.uint8:
                frames = (frames * 255.0 + 0.5).astype(np.uint8)
        if frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError(f"Decoder returned invalid video frames with shape {frames.shape}.")
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_file_obj:
            temp_path = Path(temp_file_obj.name)
        try:
            fps = self._get_video_fps()
            encode_video(frames, fps, str(temp_path))
            dest = ProjectFileDestination.from_situation(filename="video.mp4", situation="save_node_output")
            saved = dest.write_bytes(temp_path.read_bytes())
            output_video = VideoUrlArtifact(saved.location)
            self.set_parameter_value("output_video", output_video)
            self.parameter_output_values["output_video"] = output_video
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def _publish_image(self, decoded: list[Image.Image] | np.ndarray) -> None:
        import numpy as np
        from PIL import Image

        frame = decoded[0] if isinstance(decoded, list) else (decoded[0] if decoded.ndim == 4 else decoded)
        if isinstance(frame, np.ndarray):
            if frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError(f"Decoder returned invalid image data with shape {frame.shape}.")
            frame = (frame * 255.0 + 0.5).astype(np.uint8)
            image = Image.fromarray(frame, mode="RGB")
        else:
            image = frame.convert("RGB")
        image_artifact = pil_to_image_artifact(image)
        self.set_parameter_value("output_image", image_artifact)
        self.parameter_output_values["output_image"] = image_artifact
