from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar, cast, override

from diffusers.modular_pipelines.ltx.before_denoise import (  # type: ignore[reportMissingImports]
    LTXPrepareLatentsStep,
    LTXSetTimestepsStep,
)
from diffusers.modular_pipelines.modular_pipeline import (  # type: ignore[reportMissingImports]
    ModularPipeline,
    ModularPipelineBlocks,
    PipelineState,
    SequentialPipelineBlocks,
)

from modular_diffusion_nodes_library.artifact_utils.inpaint_mask_artifact import InpaintMaskArtifact
from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
from modular_diffusion_nodes_library.latent_pipeline_drivers.base_driver import LatentPipelineDriver
from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_types import (
    DecodeOutputType,
    DecodeResult,
    GeneratorState,
    ImageMedia,
    PipelineOutput,
    VideoMedia,
)
from modular_diffusion_nodes_library.masked_denoise.driver_integration import (
    CallbackLatentContext,
    PreparedCallbackLatent,
)
from modular_diffusion_nodes_library.memory_family import MemoryFamily
from modular_diffusion_nodes_library.misc.schedule_utils import strength_for_step_index
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_payload import (
    MediaGenConditioningPayload,
    normalize_to_payloads,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import (
    ConditioningMode,
    MediaGenConditioningKey,
    resolve_conditioning_image,
    resolve_conditioning_video,
    resolve_frame_index,
)
from modular_diffusion_nodes_library.utils.pipeline_utils import create_pipe_variant
from modular_diffusion_nodes_library.utils.torch_utils import no_grad

if TYPE_CHECKING:
    import torch  # type: ignore[reportMissingImports]
    from diffusers.modular_pipelines.modular_pipeline_utils import (
        ComponentSpec,  # type: ignore[reportMissingImports]
        InputParam,  # type: ignore[reportMissingImports]
        OutputParam,  # type: ignore[reportMissingImports]
    )
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition  # type: ignore[reportMissingImports]
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")


# ------------------------------------------------------------------
# Custom composite blocks
# ------------------------------------------------------------------


class LTXSetTimestepsWithStrengthStep(ModularPipelineBlocks):
    """Slice scheduler timesteps based on img2img strength.

    Must run after ``LTXSetTimestepsStep`` which populates
    ``components.scheduler.timesteps``.
    """

    model_name = "ltx"

    @property
    def expected_components(self) -> list[ComponentSpec]:
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            ComponentSpec,
        )
        from diffusers.schedulers import FlowMatchEulerDiscreteScheduler  # type: ignore[reportMissingImports]

        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def inputs(self) -> list[InputParam]:
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            InputParam,
        )

        return [
            InputParam("timesteps", required=True),
            InputParam("num_inference_steps", required=True),
            InputParam("strength", default=0.6),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            OutputParam,
        )

        return [
            OutputParam("timesteps", type_hint=torch.Tensor),
            OutputParam("num_inference_steps", type_hint=int),
        ]

    @no_grad
    def __call__(self, components, state: PipelineState):
        block_state = cast(Any, self.get_block_state(state))

        init_timestep = min(
            block_state.num_inference_steps * block_state.strength,
            block_state.num_inference_steps,
        )
        t_start = int(max(block_state.num_inference_steps - init_timestep, 0))
        timesteps = components.scheduler.timesteps[t_start * components.scheduler.order :]
        if hasattr(components.scheduler, "set_begin_index"):
            components.scheduler.set_begin_index(t_start * components.scheduler.order)

        block_state.timesteps = timesteps
        block_state.num_inference_steps = block_state.num_inference_steps - t_start

        self.set_block_state(state, block_state)
        return components, state


class LTXScaleNoiseStep(ModularPipelineBlocks):
    """Add noise to image latents via ``scheduler.scale_noise``.

    Expects noise in ``latents``, clean encoded latent in ``image_latents``,
    and the timestep schedule (already sliced for strength) in ``timesteps``.
    """

    model_name = "ltx"

    @property
    def expected_components(self) -> list[ComponentSpec]:
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            ComponentSpec,
        )
        from diffusers.schedulers import FlowMatchEulerDiscreteScheduler  # type: ignore[reportMissingImports]

        return [ComponentSpec("scheduler", FlowMatchEulerDiscreteScheduler)]

    @property
    def inputs(self) -> list[InputParam]:
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            InputParam,
        )

        return [
            InputParam("latents", required=True),
            InputParam("image_latents", required=True),
            InputParam("timesteps", required=True),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            OutputParam,
        )

        return [OutputParam("latents", type_hint=torch.Tensor)]

    @no_grad
    def __call__(self, components, state: PipelineState):

        block_state = cast(Any, self.get_block_state(state))

        latent_timestep = block_state.timesteps[:1].repeat(block_state.latents.shape[0])
        block_state.latents = components.scheduler.scale_noise(
            block_state.image_latents, latent_timestep, block_state.latents
        )

        self.set_block_state(state, block_state)
        return components, state


class LTXAddNoiseStep(SequentialPipelineBlocks):
    """Add noise to image latents for img2img workflows.

    Composes SetTimesteps -> SetTimestepsWithStrength -> ScaleNoise.
    The scheduler handles dynamic shift (mu) via LTXSetTimestepsStep,
    then strength slicing, then scale_noise.
    """

    model_name = "ltx"  # type: ignore[reportIncompatibleMethodOverride]
    block_classes = [
        LTXSetTimestepsStep,
        LTXSetTimestepsWithStrengthStep,
        LTXScaleNoiseStep,
    ]
    block_names = ["set_timesteps", "set_timesteps_with_strength", "scale_noise"]


# ------------------------------------------------------------------
# Driver
# ------------------------------------------------------------------


class LTXLatentPipelineDriver(LatentPipelineDriver):
    """Hybrid driver for LTX Video pipelines.

    Uses the standard ``LTXPipeline`` for denoising and modular pipeline
    blocks for create_noise_latent, decode, and encode.

    Latents at the driver boundary are in **unpacked 5D** format
    ``[B, C, T, H, W]``.  Packing/unpacking is handled internally via
    ``_prepare_input_latent`` / ``prepare_output_latent``.
    """

    memory_family: ClassVar[MemoryFamily | None] = MemoryFamily.VIDEO_DIT_JOINT_SDPA
    produces_video: ClassVar[bool] = True
    video_fps: ClassVar[int] = 25

    def __init__(self, pipe: DiffusionPipeline):
        super().__init__(pipe)

    @override
    def _get_temporal_alignment(self) -> int | None:
        return self.pipe.vae.temporal_compression_ratio

    @override
    def _get_spatial_alignment(self) -> int:
        return self.pipe.vae.spatial_compression_ratio

    @override
    def _create_modular_pipe(self) -> ModularPipeline:
        from diffusers.modular_pipelines.ltx.modular_blocks_ltx import (  # type: ignore[reportMissingImports]
            LTXAutoBlocks,
        )

        return LTXAutoBlocks().init_pipeline()

    @classmethod
    @override
    def can_make_control_pipe_from_standard(cls, control_net_model_lists: list[str] | str | None) -> bool:
        return False

    @property
    def _vae_spatial_compression_ratio(self) -> int:
        return self.modular_pipe.vae_spatial_compression_ratio

    @property
    def _vae_temporal_compression_ratio(self) -> int:
        return self.modular_pipe.vae_temporal_compression_ratio

    @override
    def prepare_output_latent(
        self, latents_from_pipe: torch.Tensor, latents_source_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Unpack 2D token latents back to 5D ``[B, C, T, H, W]``."""
        if latents_from_pipe.ndim == 5:
            return latents_from_pipe

        num_frames, height, width = latents_source_shape[-3], latents_source_shape[-2], latents_source_shape[-1]
        return self._unpack_latents(latents_from_pipe, height, width, num_frames)

    @override
    def _prepare_input_latent(self, latents: torch.Tensor, latents_source_shape: tuple[int, ...]) -> torch.Tensor:
        """Pack a public 5D latent into the 2D token layout ``LTXPipeline`` takes."""
        return self._pack_latents(latents)

    @override
    def _prepare_callback_latent(  # noqa: ARG002
        self, latents: torch.Tensor, context: CallbackLatentContext
    ) -> PreparedCallbackLatent:
        """Pass packed callback latents through and pack public source latents and masks."""
        if latents.ndim == 3:
            prepared = PreparedCallbackLatent(latents=latents)
        else:
            prepared = PreparedCallbackLatent(latents=self._pack_latents(latents))
        return prepared

    @override
    def _extract_latents_from_output(self, pipe_output: Any) -> PipelineOutput:
        """LTX pipeline with output_type='latent' returns packed latents under .frames."""
        return PipelineOutput(media=pipe_output.frames)

    # ------------------------------------------------------------------
    # Latent creation
    # ------------------------------------------------------------------

    @override
    def create_noise_latent(self, source_shape: tuple[int, ...], generator_state: GeneratorState) -> LatentArtifact:
        """Create a raw noise latent via modular pipeline block.

        Returns unpacked 5D latent ``[B, C, T, H, W]``.
        The block produces packed latents; we unpack before returning.
        """
        import torch  # type: ignore[reportMissingImports]

        num_frames, height, width = source_shape[-3], source_shape[-2], source_shape[-1]
        generator = generator_state.to_generator()
        output_state = self._call_block(
            LTXPrepareLatentsStep(),
            height=height,
            width=width,
            num_frames=num_frames,
            batch_size=1,
            num_videos_per_prompt=1,
            generator=generator,
        )
        packed_latents = self._get_required(output_state, "latents", torch.Tensor)
        latents = self._unpack_latents(packed_latents, height, width, num_frames)
        return self._make_latent_artifact(
            latents,
            source_shape=source_shape,
            meta=GeneratorState.from_generator(generator).as_meta(),
        )

    @override
    def add_noise_to_latent(
        self,
        latent: LatentArtifact,
        generator_state: GeneratorState,
        num_inference_steps: int,
        start_step: int,
    ) -> LatentArtifact:
        """Add noise to image latents via modular pipeline blocks.

        Uses LTXSetTimesteps -> SetTimestepsWithStrength -> ScaleNoise
        so the scheduler computes the correct timestep from strength
        and calls scale_noise internally.
        """
        import torch  # type: ignore[reportMissingImports]

        device, dtype = self._get_device_and_type()
        source_shape = latent.source_shape
        latents = latent.to_torch(device=device, dtype=dtype)
        num_frames, height, width = source_shape[-3], source_shape[-2], source_shape[-1]

        noise_artifact = self.create_noise_latent(source_shape, generator_state)
        noise = noise_artifact.to_torch(device=device, dtype=dtype)
        output_state = self._call_block(
            LTXAddNoiseStep(),
            latents=noise,
            image_latents=latents,
            num_inference_steps=num_inference_steps,
            strength=strength_for_step_index(start_step, num_inference_steps),
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=self.video_fps,
        )
        noise_generator_state = GeneratorState.from_artifact(noise_artifact) or generator_state
        return self._make_latent_artifact(
            self._get_required(output_state, "latents", torch.Tensor),
            source_shape=source_shape,
            upstream=latent,
            meta=noise_generator_state.as_meta(),
        )

    # ------------------------------------------------------------------
    # VAE encode / decode (modular blocks)
    # ------------------------------------------------------------------

    @override
    def decode_latent(self, latent: LatentArtifact, output_type: DecodeOutputType = "pil") -> DecodeResult:
        """Decode a 5D video latent and return frames as PIL images."""
        from diffusers.modular_pipelines.ltx.decoders import LTXVaeDecoderStep  # type: ignore[reportMissingImports]

        device, dtype = self._get_device_and_type()
        latents = latent.to_torch(device=device, dtype=dtype)

        output_state = self._call_block(
            LTXVaeDecoderStep(),
            latents=latents,
            batch_size=1,
            dtype=dtype,
            output_type=output_type,
            decode_timestep=0.0,
        )
        return self._get_decoded_media(output_state, "videos", output_type, is_video=True)

    @override
    def encode_media(self, media: ImageMedia | VideoMedia, generator_state: GeneratorState) -> LatentArtifact:
        """Encode an image or video into a 5D latent ``[B, C, T, H, W]``."""
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.ltx.modular_blocks_ltx import (  # type: ignore[reportMissingImports]
            LTXAutoVaeEncoderStep,
        )
        from diffusers.video_processor import VideoProcessor  # type: ignore[reportMissingImports]

        generator = generator_state.to_generator()
        if isinstance(media, ImageMedia):
            image = media.image
            if not isinstance(image, torch.Tensor):
                image = image.convert("RGB")
            output_state = self._call_block(LTXAutoVaeEncoderStep(), image=image, generator=generator)
            return self._make_latent_artifact(
                self._get_required(output_state, "image_latents", torch.Tensor), source_shape=media.source_shape
            )

        device, dtype = self._get_device_and_type()
        vae = self.modular_pipe.vae

        video_processor = VideoProcessor(vae_scale_factor=self._vae_spatial_compression_ratio)
        video_tensor = video_processor.preprocess_video(media.frames)  # [1, 3, T, H, W]
        video_tensor = video_tensor.to(device=device, dtype=dtype)

        with torch.no_grad():
            latents = vae.encode(video_tensor).latent_dist.sample(
                generator=generator
            )  # [1, C, T_latent, H_latent, W_latent]

        latents = latents.to(dtype=dtype)
        latents_mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)
        latents_std = vae.latents_std.view(1, -1, 1, 1, 1).to(device=device, dtype=dtype)
        latents = (latents - latents_mean) * vae.config.scaling_factor / latents_std
        return self._make_latent_artifact(latents, source_shape=media.source_shape)

    # ------------------------------------------------------------------
    # Denoise (standard pipeline)
    # ------------------------------------------------------------------

    @override
    def denoise_latent(
        self,
        latent: LatentArtifact | InpaintMaskArtifact,
        num_inference_steps: int,
        generator_state: GeneratorState,
        callback: Any = None,
        start_step: int = 0,
        end_step: int = -1,
        return_fully_denoised: bool = False,
        **kwargs: Any,
    ) -> LatentArtifact:
        """Denoise using the standard LTXPipeline.

        Pre-packs the latent (or swaps to LTXConditionPipeline) before delegating to base.
        """
        from diffusers import LTXConditionPipeline  # type: ignore[reportMissingImports]

        source_shape = latent.source_shape

        media_gen_conditioning_payloads = normalize_to_payloads(kwargs.pop(MediaGenConditioningKey.OUTPUT, None))
        original_pipe = self._pipe

        if media_gen_conditioning_payloads is not None and kwargs.get("_masked_latent_artifact") is not None:
            raise NotImplementedError(
                f"Attempted to run masked denoising with {self.driver_namespace}. Failed with media conditioning "
                "connected because LTX video conditioning does not support masked denoising yet."
            )

        if media_gen_conditioning_payloads is not None:
            video_condition_list = self._build_video_conditions(media_gen_conditioning_payloads, source_shape)
            kwargs["conditions"] = video_condition_list
            # LTXConditionPipeline takes the public 5D latent; packing is for LTXPipeline only.
            device, dtype = self._get_device_and_type()
            kwargs["latents"] = latent.to_torch(device=device, dtype=dtype)
            torch_dtype = self._get_torch_type(self._pipe)
            self._pipe = create_pipe_variant(original_pipe, LTXConditionPipeline, torch_dtype=torch_dtype)
        else:
            device, dtype = self._get_device_and_type()
            latents = latent.to_torch(device=device, dtype=dtype)
            latents = self._pack_latents(latents)
            # Pre-set so base does not overwrite
            kwargs["latents"] = latents

        kwargs.setdefault("num_frames", source_shape[-3])

        try:
            denoised_artifact = super().denoise_latent(
                latent,
                num_inference_steps=num_inference_steps,
                generator_state=generator_state,
                callback=callback,
                start_step=start_step,
                end_step=end_step,
                return_fully_denoised=return_fully_denoised,
                **kwargs,
            )
        finally:
            self._pipe = original_pipe

        return denoised_artifact

    # ------------------------------------------------------------------
    # Packing / Unpacking helpers
    # ------------------------------------------------------------------

    def _pack_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Pack 5D latent ``[B, C, T, H, W]`` into 2D token format."""
        return self.modular_pipe.pachifier.pack_latents(latents)

    def _unpack_latents(self, latents: torch.Tensor, height: int, width: int, num_frames: int) -> torch.Tensor:
        """Unpack 2D token latents back to 5D ``[B, C, T, H, W]``."""
        latent_num_frames = (num_frames - 1) // self._vae_temporal_compression_ratio + 1
        latent_height = height // self._vae_spatial_compression_ratio
        latent_width = width // self._vae_spatial_compression_ratio
        pachifier = self.modular_pipe.pachifier
        base_token_count = (
            (latent_num_frames // pachifier.config.patch_size_t)
            * (latent_height // pachifier.config.patch_size)
            * (latent_width // pachifier.config.patch_size)
        )
        if latents.shape[1] > base_token_count:
            latents = latents[:, -base_token_count:]
        return pachifier.unpack_latents(latents, latent_num_frames, latent_height, latent_width)

    def _build_video_conditions(
        self,
        media_gen_conditioning_payloads: list[MediaGenConditioningPayload],
        latents_source_shape: tuple[int, ...],
    ) -> list[LTXVideoCondition]:
        """Convert typed conditioning payloads into LTXVideoCondition objects."""
        from diffusers.pipelines.ltx.pipeline_ltx_condition import (
            LTXVideoCondition,  # type: ignore[reportMissingImports]
        )

        video_condition_list: list[LTXVideoCondition] = []
        num_frames = latents_source_shape[-3]
        for payload in media_gen_conditioning_payloads:
            if payload.mode is ConditioningMode.IMAGE:
                for entry in payload.entries:
                    image = resolve_conditioning_image(entry.artifact)
                    frame_index = self._resolve_frame_index(entry.frame_index, num_frames)
                    video_condition_list.append(
                        LTXVideoCondition(image=image, frame_index=frame_index, strength=entry.strength)
                    )
            elif payload.mode is ConditioningMode.VIDEO:
                entry = payload.entries[0]
                video = resolve_conditioning_video(entry.artifact)
                frame_index = self._resolve_frame_index(entry.frame_index, num_frames)
                video_condition_list.append(
                    LTXVideoCondition(video=video, frame_index=frame_index, strength=entry.strength)
                )
            else:
                msg = f"Failed to build LTX video conditioning because mode '{payload.mode.value}' is unsupported."
                raise ValueError(msg)
        return video_condition_list

    @staticmethod
    def _resolve_frame_index(frame_index: int | str, num_of_frames: int) -> int:
        # Resolve symbolic FramePosition values first; ints pass through unchanged.
        resolved = resolve_frame_index(frame_index, num_of_frames)
        # No upper bound check: LTX conditioning supports frame_index >= num_frames
        # for future-frame positioning via positional encodings (tokens are concatenated,
        # not indexed into the latent tensor).
        if resolved < -1:
            raise ValueError(f"Unsupported frame_index {resolved} for LTX conditioning. Only >= -1 are supported.")
        if resolved == -1:
            return num_of_frames - 1
        return resolved
