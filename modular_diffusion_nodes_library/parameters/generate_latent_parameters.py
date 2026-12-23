from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar

from griptape.artifacts import ImageArtifact, ImageUrlArtifact
from griptape_nodes.exe_types.core_types import Parameter, ParameterList, ParameterMode
from griptape_nodes.exe_types.node_types import BaseNode

from modular_diffusion_nodes_library.artifact_utils.inpaint_mask_artifact import (
    InpaintMaskArtifact,  # type: ignore[reportMissingImports]
)
from modular_diffusion_nodes_library.artifact_utils.latent_artifact import (
    LatentArtifact,  # type: ignore[reportMissingImports]
)
from modular_diffusion_nodes_library.artifact_utils.masked_latent_artifact import MaskedLatentArtifact
from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import (
    ControlNetDiffusionPipelineArtifact,
    DiffusionPipelineArtifact,
)
from modular_diffusion_nodes_library.latent_pipeline_drivers.base_driver import LatentPipelineDriver
from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_factory import (
    create_driver,
    get_driver_class,
    get_driver_spec,
)
from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_types import (
    DecodeResult,
    GeneratorState,
    without_generator_state,
)
from modular_diffusion_nodes_library.utils.config_utils import get_config_value
from modular_diffusion_nodes_library.utils.directory_utils import get_intermediates_directory_path
from modular_diffusion_nodes_library.utils.image_utils import load_image_from_url_artifact
from modular_diffusion_nodes_library.utils.pillow_utils import image_artifact_to_pil, pil_to_image_artifact

if TYPE_CHECKING:
    import torch  # type: ignore[import]
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]
    from PIL.Image import Image  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")


DEFAULT_NUM_INFERENCE_STEPS = 20


class DiffusionPipelineGenerateLatentParameters:
    CONTROL_NET_PARAM_NAME: ClassVar = "controlnet_parameters"
    ADDITIONAL_PARAM_NAME: ClassVar = "additional_parameters"

    def __init__(self, node: BaseNode):
        self._node = node

    def add_input_parameters(self) -> None:
        input_latent_param = Parameter(
            name="input_latent",
            input_types=["LatentArtifact", "InpaintMaskArtifact", "MaskedLatentArtifact"],
            type="LatentArtifact",
            tooltip="Input latent tensor, an inpaint artifact, or a masked latent artifact.",
            allowed_modes={ParameterMode.INPUT},
            serializable=False,
        )
        input_latent_param.set_badge(
            variant="help",
            title="Three input modes",
            message=(
                "What you connect here determines the generation mode:\n\n"
                "***Empty Latent*** (from Empty Latents node) — "
                "ENABLE 'add_noise' for text-to-image / text-to-video. Denoising starts from pure noise.\n\n"
                "***Noise Latent*** (from Create Noise Latent) — "
                "text-to-image / text-to-video. Denoising starts from pure noise.\n\n"
                "***Already-diffused or encoded LatentArtifact*** (output of a previous Generate node, "
                "or from a VAE Encode node) — image-to-image or refinement. "
                "Enable `add_noise` to blend the input with noise before denoising.\n\n"
                "***InpaintMaskArtifact*** (from a VAE Mask Encode node) — inpainting. "
                "The node automatically switches to the inpaint pipeline and hides `add_noise`. "
                "Only the masked region is regenerated; the rest of the image is preserved.\n\n"
                "***MaskedLatentArtifact*** (from Set Latent Mask) — masked denoising. "
                "Enable `add_noise`: without it denoising starts from the clean source image instead of noise. "
                "The mask is applied at every step without switching to a native inpaint pipeline, and "
                "`start_step` / `end_step` select the schedule window."
            ),
        )
        self._node.add_parameter(input_latent_param)

    def add_output_parameters(self) -> None:
        self._node.add_parameter(
            Parameter(
                name="output_latent",
                type="LatentArtifact",
                tooltip="Denoised output latent. Connect to a VAE Decode node to render the final image/video.",
                allowed_modes={ParameterMode.OUTPUT},
                serializable=False,
            )
        )

    def add_property_parameters(self) -> None:
        add_noise_param = Parameter(
            name="add_noise",
            default_value=True,
            type="bool",
            tooltip=(
                "Blend the input latent with noise before denoising. On by default. Keep it on for text-to-image "
                "and text-to-video from an empty latent, image-to-image, video-to-video, refinement, and masked "
                "denoising. Turn it off when the input is already noise, such as Create Noise Latent."
            ),
            allowed_modes={ParameterMode.PROPERTY},
        )
        add_noise_param.set_badge(
            variant="help",
            title="Noising the input",
            message=(
                "When enabled, the input latent is blended with noise before denoising starts. "
                "The blend amount is controlled by `start_step` relative to `num_inference_steps`: "
                "a higher `start_step` adds less noise and keeps the output closer to the input. "
                "A `start_step` of 0 adds maximum noise — effectively ignoring the input content.\n\n"
                "It is on by default. Keep it on whenever the input is a clean encoded image or an empty latent, "
                "including masked denoising from Set Latent Mask. For text-to-image and text-to-video, start from "
                "Create Empty Latent and set the seed on this node. Turn it off when the input is already noise, "
                "such as Create Noise Latent, because denoising then starts from the input exactly as it is."
            ),
        )
        self._node.add_parameter(add_noise_param)
        self._node.add_parameter(
            Parameter(
                name="ignore_input_seed",
                default_value=False,
                type="bool",
                tooltip=(
                    "Use the seed on this node even when the input latent carries its own random state, such as the "
                    "output of another Generate Latent. Off by default, so chained nodes continue the random "
                    "sequence of the first one and the seed here has no effect. Needs add_noise on for most models."
                ),
                allowed_modes={ParameterMode.PROPERTY},
            )
        )
        start_step_param = Parameter(
            name="start_step",
            default_value=0,
            type="int",
            input_types=["int"],
            tooltip="Denoising step index (0-based) to start from. Use a non-zero value to resume a multi-stage denoise.",
            allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
        )
        start_step_param.set_badge(
            variant="help",
            title="Multi-stage denoising",
            message=(
                "Run only a portion of the denoising schedule — useful for multi-stage refinement:\n\n"
                "- `start_step` — step to begin from (0 = the very start)\n"
                "- `end_step` — step to stop at (−1 = run to the end of the number of steps)"
            ),
        )
        self._node.add_parameter(start_step_param)
        self._node.add_parameter(
            Parameter(
                name="end_step",
                default_value=-1,
                type="int",
                input_types=["int"],
                tooltip="Denoising step index (0-based) to stop at. Use -1 to run all remaining steps. Set lower than num_inference_steps to leave the latent partially noised for downstream stages.",
                allowed_modes={ParameterMode.PROPERTY, ParameterMode.INPUT},
            )
        )
        self._node.add_parameter(
            Parameter(
                name="return_fully_denoised",
                default_value=False,
                type="bool",
                tooltip="When enabled, the final step is aimed at a fully clean latent (sigma 0), so stopping early with end_step still returns a denoised result.",
                allowed_modes={ParameterMode.PROPERTY},
            )
        )
        self._node.add_parameter(
            Parameter(
                name="preview_image",
                output_type="ImageUrlArtifact",
                tooltip="Live preview of intermediate denoising steps. Updated periodically during generation.",
                allowed_modes={ParameterMode.PROPERTY},
                settable=False,
            )
        )

    def remove_input_parameters(self) -> None:
        self._node.remove_parameter_element_by_name("input_latent")

    def remove_output_parameters(self) -> None:
        self._node.remove_parameter_element_by_name("output_latent")

    def _get_pipeline_class_name(self, pipeline_value: Any) -> str | None:
        if pipeline_value is None:
            return None
        if hasattr(pipeline_value, "pipeline_name"):
            return pipeline_value.pipeline_name
        return None

    def _resolve_driver_class(self, pipeline_value: Any) -> type[LatentPipelineDriver] | None:
        return get_driver_class(self._get_pipeline_class_name(pipeline_value))

    def _supports_inpainting(self, pipeline_value: Any) -> bool:
        driver_cls = self._resolve_driver_class(pipeline_value)
        if driver_cls is None:
            return False
        return driver_cls._inpaint_pipeline_class is not None

    def _is_control_net_pipeline(self, pipeline_value: Any) -> bool:
        return isinstance(pipeline_value, ControlNetDiffusionPipelineArtifact)

    def after_value_set(self, parameter: Parameter, value: Any) -> None:
        """Hide the noise settings when the input is an InpaintMaskArtifact; Inpaint flows manage noise internally."""
        if parameter.name == "input_latent":
            if isinstance(value, InpaintMaskArtifact):
                self._node.hide_parameter_by_name("add_noise")
                self._node.hide_parameter_by_name("ignore_input_seed")
            else:
                self._node.show_parameter_by_name("add_noise")
                self._node.show_parameter_by_name("ignore_input_seed")

    def add_or_remove_control_net_parameter(self, current_pipeline: Any, new_pipeline: Any) -> None:
        if self._is_control_net_pipeline(current_pipeline) and not self._is_control_net_pipeline(new_pipeline):
            self._node.remove_parameter_element_by_name(
                DiffusionPipelineGenerateLatentParameters.CONTROL_NET_PARAM_NAME
            )
        elif not self._is_control_net_pipeline(current_pipeline) and self._is_control_net_pipeline(new_pipeline):
            self._node.add_parameter(
                Parameter(
                    name=DiffusionPipelineGenerateLatentParameters.CONTROL_NET_PARAM_NAME,
                    input_types=["control_parameters"],
                    default_value={},
                    type="control_parameters",
                    allowed_modes={ParameterMode.INPUT, ParameterMode.OUTPUT},
                    tooltip="ControlNet conditioning bundle from a ControlNet node. Required when the pipeline was built with ControlNet support.",
                )
            )

    def add_additional_parameters(self) -> None:
        additional_parameters_param = ParameterList(
            name=DiffusionPipelineGenerateLatentParameters.ADDITIONAL_PARAM_NAME,
            input_types=["additional_parameters", "dict"],
            default_value=[],
            type="additional_parameters",
            allowed_modes={ParameterMode.INPUT, ParameterMode.OUTPUT},
            tooltip="Extra pipeline-specific kwargs (e.g. media generation conditioning).",
        )
        additional_parameters_param.set_badge(
            variant="help",
            title="Pipeline-specific inputs",
            message=(
                "Use this only when a selected pipeline requires extra structured inputs. "
                "For example, connect a Set Reference Media output for LTX/WAN video workflows. "
                "Or add any key/value pair and it will be forwarded to the selected pipeline as a kwarg. "
                "If the same key appears multiple times, values are merged into a list."
            ),
        )
        self._node.add_parameter(additional_parameters_param)

    @staticmethod
    def update_end_parameters(current_end_parameters: list[str], is_control_net_pipeline: bool) -> list[str]:
        end_parameters = current_end_parameters
        if is_control_net_pipeline:
            end_parameters = [DiffusionPipelineGenerateLatentParameters.CONTROL_NET_PARAM_NAME] + end_parameters
        end_parameters = [DiffusionPipelineGenerateLatentParameters.ADDITIONAL_PARAM_NAME] + end_parameters
        return end_parameters

    def process_pipeline(self, pipe: DiffusionPipeline, pipeline_class: str | None, pipe_kwargs: dict) -> None:
        self._node.clear_cancellation()
        num_inference_steps = self.get_num_inference_steps()
        # Default to False for better performance - preview intermediates slow down inference
        enable_preview = get_config_value("modular_diffusion_library.enable_image_preview_intermediates", default=False)

        first_iteration_time = None
        latent_pipeline_driver = create_driver(pipe, pipeline_class)
        strength_affected_steps = self.get_strength_affected_steps(num_inference_steps)

        input_latent_artifact = self._node.get_parameter_value("input_latent")
        if input_latent_artifact is None:
            raise RuntimeError("Input latent is missing.")
        source_shape = input_latent_artifact.source_shape

        def callback_on_step_end(
            pipe: DiffusionPipeline,
            i: int,
            _t: int,
            callback_kwargs: dict,
        ) -> dict:
            nonlocal first_iteration_time
            # Check for cancellation request
            if self._node.is_cancellation_requested:
                if hasattr(pipe, "_interrupt"):
                    pipe._interrupt = True
                self._node.log_params.append_to_logs("Cancellation requested, stopping after this step...\n")  # type: ignore[reportAttributeAccessIssue]
                return callback_kwargs

            if first_iteration_time is None:
                first_iteration_time = datetime.now(tz=UTC)
            if enable_preview:
                self.publish_output_image_preview_latents(
                    callback_kwargs["latents"], source_shape, latent_pipeline_driver
                )
            if i == 0:
                self._node.progress_bar_component.increment()  # type: ignore[reportAttributeAccessIssue]
            else:
                self._node.log_params.append_to_logs(  # type: ignore[reportAttributeAccessIssue]
                    f"Completed inference step {i + 1} of {strength_affected_steps}. {f'{(datetime.now(tz=UTC) - first_iteration_time).total_seconds() / i:.2f}'} s/it\n"
                )
                self._node.progress_bar_component.increment()  # type: ignore[reportAttributeAccessIssue]
            return {}

        self._node.progress_bar_component.initialize(strength_affected_steps)  # type: ignore[reportAttributeAccessIssue]
        input_latent_for_denoise = self._prepare_input_latent(input_latent_artifact, latent_pipeline_driver)
        if input_latent_for_denoise is None:
            raise ValueError("Failed to prepare input latent for the pipeline.")

        if self.end_step == 0 and self.add_noise():
            # Noise-only shortcut — skip denoising entirely
            output_latent_artifact = input_latent_for_denoise
        else:
            pipe_kwargs = self.update_kwargs(pipe_kwargs)
            if isinstance(input_latent_artifact, MaskedLatentArtifact):
                pipe_kwargs["_masked_latent_artifact"] = input_latent_artifact
            output_latent_artifact = latent_pipeline_driver.denoise_latent(
                input_latent_for_denoise,
                num_inference_steps,
                callback=callback_on_step_end,
                start_step=self.start_step,
                end_step=self.end_step,
                return_fully_denoised=self.return_fully_denoised,
                generator_state=self._resolve_generator_state(input_latent_for_denoise),
                **pipe_kwargs,
            )
        self.publish_output_latent(output_latent_artifact)  # type: ignore[reportArgumentType]
        self._node.log_params.append_to_logs("Done.\n")  # type: ignore[reportAttributeAccessIssue]

    def _prepare_input_latent(
        self,
        input_latent_artifact: LatentArtifact | InpaintMaskArtifact | MaskedLatentArtifact,
        latent_pipeline_driver: LatentPipelineDriver,
    ) -> LatentArtifact | InpaintMaskArtifact | None:
        if input_latent_artifact is None:
            raise ValueError("Input latent is missing")
        if isinstance(input_latent_artifact, InpaintMaskArtifact):
            # Inpaint flows manage their own noising inside denoise_latent.
            return input_latent_artifact
        if isinstance(input_latent_artifact, MaskedLatentArtifact):
            if input_latent_artifact.source_latent is None:
                raise ValueError(
                    f"Attempted to prepare the input latent for {self._node.name}. Failed with a MaskedLatentArtifact "
                    "that has no source_latent because Set Latent Mask must be given an encoded latent."
                )
            prepared_input_latent_artifact = input_latent_artifact.source_latent
        else:
            prepared_input_latent_artifact = input_latent_artifact
        if self.ignore_input_seed():
            prepared_input_latent_artifact = without_generator_state(prepared_input_latent_artifact)
        if not self.add_noise():
            return prepared_input_latent_artifact

        return latent_pipeline_driver.add_noise_to_latent(
            prepared_input_latent_artifact,
            self._resolve_generator_state(prepared_input_latent_artifact),
            self.get_num_inference_steps(),
            self.start_step,
        )

    def publish_output_latent(self, output_latent_artifact: LatentArtifact) -> None:
        self._node.publish_update_to_parameter("output_latent", output_latent_artifact)
        self._node.set_parameter_value("output_latent", output_latent_artifact)
        self._node.parameter_output_values["output_latent"] = output_latent_artifact

    def latents_to_image_pil(
        self, latents: torch.Tensor, source_shape: tuple[int, ...], latent_pipeline_driver: LatentPipelineDriver
    ) -> DecodeResult:
        unpacked = latent_pipeline_driver.prepare_output_latent(latents, source_shape)
        preview_artifact = latent_pipeline_driver._make_latent_artifact(unpacked, source_shape=source_shape)
        return latent_pipeline_driver.decode_latent(preview_artifact, output_type="pil")

    def publish_output_image_preview_latents(
        self, latents: torch.Tensor, source_shape: tuple[int, ...], latent_pipeline_driver: LatentPipelineDriver
    ) -> None:
        from PIL.Image import Image

        preview_image_pil = self.latents_to_image_pil(latents, source_shape, latent_pipeline_driver).media
        if isinstance(preview_image_pil, list):
            preview_image_pil = preview_image_pil[0]
        if not isinstance(preview_image_pil, Image):
            # Can't preview if the output isn't a PIL image
            return
        preview_image_artifact = pil_to_image_artifact(
            preview_image_pil, directory_path=get_intermediates_directory_path()
        )
        self._node.publish_update_to_parameter("preview_image", preview_image_artifact)

    def get_num_inference_steps(self) -> int:
        return int(self._node.get_parameter_value("num_inference_steps"))

    def add_noise(self) -> bool:
        return bool(self._node.get_parameter_value("add_noise"))

    def ignore_input_seed(self) -> bool:
        return bool(self._node.get_parameter_value("ignore_input_seed"))

    def get_seed(self) -> int:
        return int(self._node.get_parameter_value("seed"))

    def _resolve_generator_state(
        self, upstream: LatentArtifact | InpaintMaskArtifact | MaskedLatentArtifact
    ) -> GeneratorState:
        """Return GeneratorState from upstream meta, or build one from the UI seed."""
        return GeneratorState.from_artifact(upstream) or GeneratorState.from_seed(self.get_seed())

    @property
    def start_step(self) -> int:
        return int(self._node.get_parameter_value("start_step"))

    @property
    def end_step(self) -> int:
        return int(self._node.get_parameter_value("end_step"))

    @property
    def return_fully_denoised(self) -> bool:
        return bool(self._node.get_parameter_value("return_fully_denoised"))

    def get_strength_affected_steps(self, num_inference_steps: int) -> int:
        start_step = min(self.start_step, num_inference_steps)
        if self.end_step == -1:
            end_step = num_inference_steps
        else:
            end_step = min(self.end_step, num_inference_steps)
        return max(end_step - start_step, 0)

    def get_control_net_parameters(self) -> dict[str, Any] | None:
        control_net_parameters = self._node.get_parameter_value(
            DiffusionPipelineGenerateLatentParameters.CONTROL_NET_PARAM_NAME
        )
        if control_net_parameters is not None:
            return control_net_parameters
        return None

    @staticmethod
    def _get_control_image_pil(control_image_artifact: ImageArtifact | ImageUrlArtifact) -> Image:
        if isinstance(control_image_artifact, ImageUrlArtifact):
            control_image_artifact = load_image_from_url_artifact(control_image_artifact)
        control_image_pil = image_artifact_to_pil(control_image_artifact)
        control_image_pil = control_image_pil.convert("RGB")
        return control_image_pil

    def update_kwargs(self, pipe_kwargs: dict[str, Any]) -> dict[str, Any]:
        additional_params = self._node.get_parameter_value(
            DiffusionPipelineGenerateLatentParameters.ADDITIONAL_PARAM_NAME
        )
        if additional_params:
            for additional_param in additional_params:
                if isinstance(additional_param, dict):
                    self._merge_additional_param(pipe_kwargs, additional_param)

        pipeline_value = self._node.get_parameter_value("pipeline")
        if self._is_control_net_pipeline(pipeline_value):
            control_net_parameters = self.get_control_net_parameters()
            if control_net_parameters:
                for key, value in control_net_parameters.items():
                    if isinstance(value, (ImageArtifact, ImageUrlArtifact)):
                        pipe_kwargs[key] = self._get_control_image_pil(value)
                    elif isinstance(value, list) and value and isinstance(value[0], (ImageArtifact, ImageUrlArtifact)):
                        pipe_kwargs[key] = [self._get_control_image_pil(artifact) for artifact in value]
                    else:
                        pipe_kwargs[key] = value
        return pipe_kwargs

    @staticmethod
    def _merge_additional_param(pipe_kwargs: dict[str, Any], additional_param: dict[str, Any]) -> None:
        """Merge an additional_param dict into pipe_kwargs.
        Keys forward as plain kwargs. Repeated keys are accumulated into a list.
        """
        for key, value in additional_param.items():
            if key not in pipe_kwargs:
                pipe_kwargs[key] = value
                continue

            existing_value = pipe_kwargs[key]
            if isinstance(existing_value, list):
                existing_value.append(value)
                continue

            pipe_kwargs[key] = [existing_value, value]

    def validate_before_node_run(self) -> list[Exception] | None:
        return self._validate_step_configuration()

    def validate_in_execution_environment(self) -> list[Exception] | None:
        """Checks that need the real latent and the real driver.

        `input_latent` holds a tensor the producing process is keeping, so reading it anywhere else
        raises; `validate_run_configuration` is a driver classmethod, so reaching it imports diffusers.
        Both are only answerable where the node runs.
        """
        if self._node.get_parameter_by_name("input_latent") is not None:
            input_latent_artifact = self._node.get_parameter_value("input_latent")
            if input_latent_artifact is None:
                return [ValueError("Input latent is required but not connected.")]

            if isinstance(input_latent_artifact, MaskedLatentArtifact):
                if input_latent_artifact.source_latent is None:
                    return [
                        ValueError(
                            f"Attempted to validate {self._node.name}. Failed with a MaskedLatentArtifact that has no "
                            "source_latent because Set Latent Mask must be given an encoded latent."
                        )
                    ]
                source_shape = input_latent_artifact.source_latent.source_shape
            else:
                source_shape = input_latent_artifact.source_shape
            if source_shape is None or len(source_shape) < 2:
                return [
                    ValueError(
                        f"Input latent has no valid source_shape (got {source_shape!r}). "
                        "Ensure the latent was created from an image or has image dimensions set."
                    )
                ]
        else:
            input_latent_artifact = None

        return self._validate_driver_run_configuration(input_latent_artifact)

    def _validate_step_configuration(self) -> list[Exception] | None:
        # No pipeline bound yet, so there is no step schedule to validate.
        if self._node.get_parameter_by_name("num_inference_steps") is None:
            return None

        node_name = self._node.name
        num_inference_steps = self._node.get_parameter_value("num_inference_steps")
        start_step = self._node.get_parameter_value("start_step")
        end_step = self._node.get_parameter_value("end_step")

        if num_inference_steps is None or num_inference_steps < 1:
            return [
                ValueError(
                    f"{node_name}: num_inference_steps={num_inference_steps} is invalid: must be a positive integer."
                )
            ]
        if start_step is None or start_step < 0:
            return [ValueError(f"{node_name}: start_step={start_step} is invalid: must be 0 or greater.")]
        if end_step is None or end_step < -1:
            return [
                ValueError(
                    f"{node_name}: end_step={end_step} is invalid: must be -1 (run all remaining steps) or 0 or greater."
                )
            ]
        if end_step > num_inference_steps:
            return [
                ValueError(
                    f"{node_name}: end_step={end_step} is invalid: must be -1 or no greater than "
                    f"num_inference_steps={num_inference_steps}."
                )
            ]
        if start_step >= num_inference_steps:
            return [
                ValueError(
                    f"{node_name}: start_step={start_step} is invalid: must be less than "
                    f"num_inference_steps={num_inference_steps}."
                )
            ]
        is_noise_only_shortcut = end_step == 0 and self.add_noise()
        if end_step != -1 and start_step >= end_step and not is_noise_only_shortcut:
            return [
                ValueError(
                    f"{node_name}: start_step={start_step} is invalid: must be less than end_step={end_step} "
                    "(use end_step=-1 to run all remaining steps)."
                )
            ]

        return None

    def _validate_driver_run_configuration(
        self,
        input_latent_artifact: LatentArtifact | InpaintMaskArtifact | MaskedLatentArtifact | None,
    ) -> list[Exception] | None:
        pipeline_value = self._node.get_parameter_value("pipeline")
        if not isinstance(pipeline_value, DiffusionPipelineArtifact):
            return None

        if isinstance(input_latent_artifact, MaskedLatentArtifact):
            driver_spec = get_driver_spec(pipeline_value.pipeline_name)
            if driver_spec is None or not driver_spec.supports_masked_denoising:
                return [
                    ValueError(
                        f"Attempted to validate {self._node.name} for masked-latent denoising. Failed with pipeline "
                        f"'{pipeline_value.pipeline_name}' because it does not support masked-latent denoising."
                    )
                ]

        driver_cls = self._resolve_driver_class(pipeline_value)
        if driver_cls is None:
            return None

        errors = driver_cls.validate_run_configuration(pipeline_value, input_latent_artifact)
        if errors:
            return errors

        return None

    @staticmethod
    def validate_pipeline_class(pipeline_class: str | None) -> bool:
        return get_driver_spec(pipeline_class) is not None
