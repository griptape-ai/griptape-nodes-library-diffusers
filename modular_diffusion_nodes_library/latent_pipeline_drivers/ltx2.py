from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING, Any, ClassVar, override

from griptape_nodes.files.path_utils import canonicalize_for_io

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
    read_driver_meta,
)
from modular_diffusion_nodes_library.masked_denoise.driver_integration import (
    CallbackLatentContext,
    PreparedCallbackLatent,
)
from modular_diffusion_nodes_library.memory_family import MemoryFamily
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_payload import (
    MediaGenConditioningPayload,
    normalize_to_payloads,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import (
    ConditioningMode,
    MediaGenConditioningKey,
    pixel_frame_index_to_latent_index,
    resize_frames_scale_to_fill,
    resolve_conditioning_image,
    resolve_conditioning_video,
    resolve_frame_index,
)
from modular_diffusion_nodes_library.utils.hdr_video_utils import linear_to_srgb
from modular_diffusion_nodes_library.utils.pipeline_utils import create_pipe_variant

if TYPE_CHECKING:
    import numpy as np  # type: ignore[reportMissingImports]
    import torch  # type: ignore[reportMissingImports]
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline
    from diffusers.pipelines.ltx2.pipeline_ltx2_condition import (
        LTX2VideoCondition,  # type: ignore[reportMissingImports]
    )
    from diffusers.pipelines.ltx2.pipeline_ltx2_hdr_lora import (
        LTX2HDRReferenceCondition,  # type: ignore[reportMissingImports]
    )
    from diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora import (
        LTX2ReferenceCondition,  # type: ignore[reportMissingImports]
    )
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]
    from PIL.Image import Image

    from modular_diffusion_nodes_library.artifact_utils.masked_latent_artifact import MaskedLatentArtifact
    from modular_diffusion_nodes_library.masked_denoise.driver_integration import PreparedMaskedDenoising


logger = logging.getLogger("modular_diffusers_nodes_library")

#: Key under which the audio latent rides in this driver's namespaced ``meta`` sub-bag.
AUDIO_LATENTS_META_KEY = "audio_latents"


def _fit_reference_frame_count[T](frames: list[T], num_frames: int, temporal_ratio: int) -> list[T]:
    """Fit an IC-LoRA reference video to a frame count the LTX-2 VAE can encode.

    The causal VAE only encodes ``1 + k * temporal_ratio`` frames. The reference is rounded up to the
    next such count by repeating its last frame, and trimmed to the longest such count within
    ``num_frames``, the output length.
    """
    max_frame_count = (num_frames - 1) // temporal_ratio * temporal_ratio + 1
    rounded_up_count = math.ceil((len(frames) - 1) / temporal_ratio) * temporal_ratio + 1
    valid_frame_count = min(rounded_up_count, max_frame_count)
    if valid_frame_count != len(frames):
        logger.warning(
            "LTX2: fitting reference video from %d to %d frames. The VAE encodes 1 + %d*k frames, "
            "and the reference can't be longer than the %d-frame output.",
            len(frames),
            valid_frame_count,
            temporal_ratio,
            num_frames,
        )

    fitted = frames[:valid_frame_count]
    fitted = fitted + [fitted[-1]] * (valid_frame_count - len(fitted))
    return fitted


def _fit_hdr_references_to_shared_length[C](reference_conditions: list[C]) -> list[C]:
    """Pad HDR reference videos to the longest one by repeating their last frame, so all references must encode to
    the same length. An image can't be padded, so image + video is rejected.
    """
    video_lengths = [len(condition.frames) for condition in reference_conditions if isinstance(condition.frames, list)]  # type: ignore[reportAttributeAccessIssue]
    image_count = len(reference_conditions) - len(video_lengths)
    shared_length = max(video_lengths, default=1)

    if image_count > 0 and shared_length > 1:
        msg = (
            f"LTX2: HDR can't mix image references with video references (found {image_count} "
            f"image(s)). Use only images, only videos, or a single reference."
        )
        raise ValueError(msg)

    fitted: list[C] = []
    for condition in reference_conditions:
        frames = condition.frames  # type: ignore[reportAttributeAccessIssue]
        if isinstance(frames, list) and len(frames) < shared_length:
            logger.warning(
                "LTX2: padding HDR reference video from %d to %d frames by repeating its last frame, "
                "so every reference encodes to the same length.",
                len(frames),
                shared_length,
            )
            padded = frames + [frames[-1]] * (shared_length - len(frames))
            condition = dataclasses.replace(condition, frames=padded)  # type: ignore[reportArgumentType]  # noqa: PLW2901
        fitted.append(condition)
    return fitted


class LTX2PipelineDriver(LatentPipelineDriver):
    memory_family: ClassVar[MemoryFamily | None] = MemoryFamily.VIDEO_DIT_JOINT_SDPA
    produces_video: ClassVar[bool] = True
    # frame_rate defaults to 24.0 in LTX2Pipeline.__call__ and its EXAMPLE_DOC_STRING.
    video_fps: ClassVar[int] = 24

    _HDR_LORA_ADAPTER_TOKEN: ClassVar[str] = "ic-lora-hdr"
    _IC_LORA_REFERENCE_KEY: ClassVar[str] = "ltx2_ic_lora_reference"
    #: Record concrete ``DiffusionPipeline`` class that produced the latent.
    _PIPELINE_CLASS_META_KEY: ClassVar[str] = "pipeline_class"

    @override
    def _get_temporal_alignment(self) -> int | None:
        return self.pipe.vae.temporal_compression_ratio

    @override
    def _get_spatial_alignment(self) -> int:
        return self.pipe.vae.spatial_compression_ratio

    @property
    def is_hdr_lora_active(self) -> bool:
        """Whether an LTX-2 HDR IC-LoRA adapter is currently loaded on ``self.pipe``.

        Matches any adapter whose name contains ``ic-lora-hdr`` (e.g.
        ``ltx-2.3-22b-ic-lora-hdr-0.9``).
        """
        token = self._HDR_LORA_ADAPTER_TOKEN
        return any(token in name.lower() for name in self._get_loaded_adapter_names())

    def _latent_was_produced_for_hdr(self, latent: LatentArtifact) -> bool:
        """Whether ``latent`` was produced by the HDR LoRA pipeline.

        Prefers the ``pipeline_class`` stamp written by ``denoise_latent``; falls
        back to ``is_hdr_lora_active`` for previews.
        """
        from diffusers.pipelines.ltx2.pipeline_ltx2_hdr_lora import (  # type: ignore[reportMissingImports]
            LTX2HDRPipeline,
        )

        stamped = read_driver_meta(latent, self._PIPELINE_CLASS_META_KEY, self.driver_namespace)
        if stamped is not None:
            return stamped == LTX2HDRPipeline.__name__
        return self.is_hdr_lora_active

    def _get_loaded_adapter_names(self) -> list[str]:
        get_list_adapters = getattr(self.pipe, "get_list_adapters", None)
        if get_list_adapters is None:
            return []
        adapters_by_component = get_list_adapters()
        return [name for names in adapters_by_component.values() for name in names]

    def _infer_reference_downscale_factor_from_loras(self) -> int | None:
        """Read `reference_downscale_factor` from any loaded IC-LoRA's safetensors metadata.

        The LoRA loaders stash safetensors header metadata on the pipe as
        ``pipe._gtn_lora_metadata[adapter_name] = {"path": ..., "metadata": {...}}``.
        LTX-2 IC-LoRA control adapters (e.g. ``...-ref0.5.safetensors``) record their
        training-time reference downscale factor under the ``reference_downscale_factor``
        key. Returns the first valid value found, or ``None``.
        """
        lora_metadata = getattr(self.pipe, "_gtn_lora_metadata", None)
        loaded_adapter_names = set(self._get_loaded_adapter_names())
        if not lora_metadata or not loaded_adapter_names:
            return None

        for adapter_name, entry in lora_metadata.items():
            if adapter_name in loaded_adapter_names:
                metadata = entry.get("metadata") or {}
                raw_value = metadata.get("reference_downscale_factor")
                if raw_value is not None:
                    try:
                        factor = float(raw_value)
                    except (TypeError, ValueError):
                        logger.warning(
                            "LTX2: ignoring non-numeric reference_downscale_factor=%r in %s",
                            raw_value,
                            entry.get("path"),
                        )
                    else:
                        if factor < 1:
                            logger.warning(
                                "LTX2: ignoring invalid reference_downscale_factor=%f in %s",
                                factor,
                                entry.get("path"),
                            )
                        else:
                            return int(factor)
        return None

    @classmethod
    @override
    def can_make_control_pipe_from_standard(cls, control_net_model_lists: list[str] | str | None) -> bool:
        return False

    @override
    def _create_modular_pipe(self) -> ModularPipeline:
        raise NotImplementedError("LTX2 pipelines do not support modular pipelines. This method should not be called.")

    def _get_num_channels_latents(self) -> int:
        transformer = getattr(self.pipe, "transformer", None) or getattr(self.pipe, "transformer_2", None)
        if transformer is None:
            raise AttributeError(
                f"Pipeline '{self.pipe.__class__.__name__}' has no 'transformer' or 'transformer_2' attribute."
            )
        return transformer.config.in_channels

    @override
    def create_noise_latent(self, source_shape: tuple[int, ...], generator_state: GeneratorState) -> LatentArtifact:
        """Return 5-D pure-noise latent [B, C, T, H, W] in VAE latent space."""
        import torch  # type: ignore[reportMissingImports]
        from diffusers.utils.torch_utils import randn_tensor  # type: ignore[reportMissingImports]

        device, _ = self._get_device_and_type()
        dtype = torch.float32

        num_frames, height, width = source_shape[-3], source_shape[-2], source_shape[-1]

        vae_spatial_ratio = getattr(self.pipe.vae, "spatial_compression_ratio", 32)
        vae_temporal_ratio = getattr(self.pipe.vae, "temporal_compression_ratio", 8)

        latent_height = height // vae_spatial_ratio
        latent_width = width // vae_spatial_ratio
        latent_frames = (num_frames - 1) // vae_temporal_ratio + 1
        num_channels_latents = self._get_num_channels_latents()

        shape = (1, num_channels_latents, latent_frames, latent_height, latent_width)
        generator = generator_state.to_generator()
        latent = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        return self._make_latent_artifact(
            latent,
            source_shape=source_shape,
            meta=GeneratorState.from_generator(generator).as_meta(),
        )

    @override
    def add_noise_to_latent(
        self, latent: LatentArtifact, generator_state: GeneratorState, num_inference_steps: int, start_step: int
    ) -> LatentArtifact:
        """Return latent that has been noised, shape should match create_noise_latent. Latent should be unpacked so it may be processed further e.g. with mask."""
        import numpy as np
        import torch  # type: ignore[reportMissingImports]
        from diffusers.pipelines.ltx2.pipeline_ltx2 import calculate_shift  # type: ignore[reportMissingImports]
        from diffusers.utils.torch_utils import randn_tensor  # type: ignore[reportMissingImports]

        device, _ = self._get_device_and_type()
        latents = latent.to_torch(device=device, dtype=torch.float32)
        scheduler = self.pipe.scheduler
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        set_timesteps_kwargs: dict[str, Any] = {"sigmas": sigmas, "device": latents.device}
        if scheduler.config.get("use_dynamic_shifting", False):
            set_timesteps_kwargs["mu"] = calculate_shift(
                scheduler.config.get("max_image_seq_len", 4096),
                scheduler.config.get("base_image_seq_len", 1024),
                scheduler.config.get("max_image_seq_len", 4096),
                scheduler.config.get("base_shift", 0.95),
                scheduler.config.get("max_shift", 2.05),
            )
        scheduler.set_timesteps(num_inference_steps, **set_timesteps_kwargs)
        timesteps = scheduler.timesteps

        if timesteps is None or len(timesteps) == 0:
            raise ValueError("Scheduler timesteps are not set. Cannot add noise to latent.")

        generator = generator_state.to_generator()
        noise = randn_tensor(latents.shape, device=latents.device, dtype=latents.dtype, generator=generator)

        latent_timestep = timesteps[start_step * scheduler.order :][:1]

        noisy = scheduler.scale_noise(latents, latent_timestep, noise)
        return self._make_latent_artifact(
            noisy,
            source_shape=latent.source_shape,
            upstream=latent,
            meta=GeneratorState.from_generator(generator).as_meta(),
        )

    @override
    def _prepare_input_latent(self, latents: torch.Tensor, latents_source_shape: tuple[int, ...]) -> torch.Tensor:
        import torch  # type: ignore[reportMissingImports]

        device, _ = self._get_device_and_type()
        latents = latents.to(device=device, dtype=torch.float32)
        return self.pipe._denormalize_latents(
            latents,
            self.pipe.vae.latents_mean,
            self.pipe.vae.latents_std,
            self.pipe.vae.config.scaling_factor,
        )

    @override
    def prepare_output_latent(
        self, latents_from_pipe: torch.Tensor, latents_source_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Return public normalized video latents; unpack packed callback tensors for preview and masked blending."""
        import torch  # type: ignore[reportMissingImports]

        device, _ = self._get_device_and_type()
        latents_from_pipe = latents_from_pipe.to(device=device, dtype=torch.float32)

        if latents_from_pipe.ndim == 3:
            return self._unpack_callback_latents(latents_from_pipe, latents_source_shape)

        return self.pipe._normalize_latents(
            latents_from_pipe,
            self.pipe.vae.latents_mean,
            self.pipe.vae.latents_std,
            self.pipe.vae.config.scaling_factor,
        )

    @override
    def _prepare_callback_latent(self, latents: torch.Tensor, context: CallbackLatentContext) -> PreparedCallbackLatent:
        """Pack public latents; split packed callback latents from the conditioning tokens that follow the video.

        Keyframe and IC-LoRA reference tokens follow the video tokens in packed callback latents, and the mask
        covers the video tokens only. ``restore`` writes the processed video tokens back in front of them.
        """
        if latents.ndim != 3:
            packed = self.pipe._pack_latents(
                latents, self.pipe.transformer_spatial_patch_size, self.pipe.transformer_temporal_patch_size
            )
            prepared = PreparedCallbackLatent(latents=packed)
        elif context.mask is None or latents.shape[1] == context.mask.shape[1]:
            prepared = PreparedCallbackLatent(latents=latents)
        else:
            video_token_count = context.mask.shape[1]

            def restore(processed: torch.Tensor) -> torch.Tensor:
                restored = latents.clone()
                restored[:, :video_token_count] = processed
                return restored

            prepared = PreparedCallbackLatent(latents=latents[:, :video_token_count], restore=restore)
        return prepared

    @override
    def _prepare_masked_denoising(
        self,
        latent: LatentArtifact | InpaintMaskArtifact,
        masked_latent: MaskedLatentArtifact,
        num_inference_steps: int,
        generator_state: GeneratorState,
        start_step: int,
        end_step: int,
        return_fully_denoised: bool,
        kwargs: dict[str, Any],
    ) -> PreparedMaskedDenoising:
        """Prepare masked denoising, never overwriting frames that index-0 conditions hold in place."""
        prepared_masked_denoising = super()._prepare_masked_denoising(
            latent=latent,
            masked_latent=masked_latent,
            num_inference_steps=num_inference_steps,
            generator_state=generator_state,
            start_step=start_step,
            end_step=end_step,
            return_fully_denoised=return_fully_denoised,
            kwargs=kwargs,
        )

        conditions = kwargs.get("conditions")
        if conditions:
            source_shape = latent.source_shape
            video_mask = self._unpack_callback_latents(prepared_masked_denoising.mask, source_shape).clone()
            held_frame_count = self._conditioned_latent_frame_count(
                conditions, video_mask.shape[2], self.pipe.vae.temporal_compression_ratio
            )
            # A mask of 1.0 keeps the model's own output, so frames the pipeline holds are never overwritten.
            video_mask[:, :, :held_frame_count] = 1.0
            prepared_masked_denoising = dataclasses.replace(
                prepared_masked_denoising,
                mask=self._prepare_callback_latent(
                    video_mask, CallbackLatentContext(source_shape=source_shape)
                ).latents,
            )

        return prepared_masked_denoising

    @staticmethod
    def _conditioned_latent_frame_count(
        conditions: list[LTX2VideoCondition], num_latent_frames: int, temporal_ratio: int
    ) -> int:
        """Leading latent frames the pipeline replaces with conditioning at index 0; later conditions ride as extra tokens."""
        held_frame_count = 0
        for condition in conditions:
            if condition.index != 0 or condition.strength <= 0:
                continue
            if isinstance(condition.frames, list):
                condition_latent_frames = (len(condition.frames) - 1) // temporal_ratio + 1
            else:
                condition_latent_frames = 1
            held_frame_count = max(held_frame_count, min(condition_latent_frames, num_latent_frames))
        return held_frame_count

    def _unpack_callback_latents(
        self, packed_latents: torch.Tensor, latents_source_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Unpack mid-loop callback latents from ``[B, S, D]`` to ``[B, C, F, H, W]``.

        The LTX2 pipeline keeps latents packed and normalized throughout the denoise loop.
        """
        pixel_num_frames = latents_source_shape[-3]
        pixel_height = latents_source_shape[-2]
        pixel_width = latents_source_shape[-1]

        vae_spatial_ratio = getattr(self.pipe.vae, "spatial_compression_ratio", 32)
        vae_temporal_ratio = getattr(self.pipe.vae, "temporal_compression_ratio", 8)

        latent_num_frames = (pixel_num_frames - 1) // vae_temporal_ratio + 1
        latent_height = pixel_height // vae_spatial_ratio
        latent_width = pixel_width // vae_spatial_ratio
        if latent_num_frames <= 0 or latent_height <= 0 or latent_width <= 0:
            raise ValueError(
                f"Attempted to unpack LTX2 callback latents. Failed with source_shape={latents_source_shape} "
                "because its dimensions are smaller than the VAE compression ratios."
            )

        patch_size = self.pipe.transformer_spatial_patch_size
        patch_size_t = self.pipe.transformer_temporal_patch_size
        base_token_count = (
            (latent_num_frames // patch_size_t) * (latent_height // patch_size) * (latent_width // patch_size)
        )
        packed_latents = packed_latents[:, :base_token_count]

        return self.pipe._unpack_latents(
            packed_latents,
            latent_num_frames,
            latent_height,
            latent_width,
            patch_size,
            patch_size_t,
        )

    @override
    def _extract_latents_from_output(self, pipe_output: Any) -> PipelineOutput:
        """LTX2 pipelines return video frames under ``.frames``; audio (if any) rides in ``.audio``."""
        audio = getattr(pipe_output, "audio", None)
        extra_meta = None
        if audio is not None:
            extra_meta = {AUDIO_LATENTS_META_KEY: audio}
        return PipelineOutput(media=pipe_output.frames, extra_meta=extra_meta)

    def _decode_hdr_to_linear_np(self, video: torch.Tensor) -> np.ndarray:
        """Convert decoded LogC3-compressed VAE output to linear HDR np.ndarray.

        Returns shape ``(B, F, H, W, 3)`` float32 with linear HDR values in ``[0, ∞)``.
        """
        import numpy as np
        from diffusers.pipelines.ltx2.image_processor import LTX2VideoHDRProcessor  # type: ignore[reportMissingImports]

        vae_spatial_ratio = getattr(self.pipe.vae, "spatial_compression_ratio", 32)
        hdr_processor = LTX2VideoHDRProcessor(vae_scale_factor=vae_spatial_ratio, hdr_transform="logc3")
        hdr = np.asarray(hdr_processor.postprocess_hdr_video(video, output_type="np"))

        logger.info(
            "LTX2PipelineDriver._decode_hdr_to_linear_np: linear HDR stats — "
            "min=%.4f max=%.4f mean=%.4f p50=%.4f p95=%.4f p99=%.4f gt1=%.2f%%",
            float(hdr[0].min()),
            float(hdr[0].max()),
            float(hdr[0].mean()),
            float(np.percentile(hdr[0], 50)),
            float(np.percentile(hdr[0], 95)),
            float(np.percentile(hdr[0], 99)),
            float((hdr[0] > 1.0).mean() * 100.0),
        )
        return hdr

    def _read_audio_latents(self, latent: LatentArtifact | InpaintMaskArtifact) -> torch.Tensor | None:
        """Return the artifact's audio latent, or ``None`` when it carries none."""
        return read_driver_meta(latent, AUDIO_LATENTS_META_KEY, self.driver_namespace)

    def _postprocess_video_output(
        self, video: torch.Tensor, latent: LatentArtifact, output_type: DecodeOutputType
    ) -> Image | list[Image] | np.ndarray:
        if self._latent_was_produced_for_hdr(latent):
            hdr_video = self._decode_hdr_to_linear_np(video)[0]  # type: ignore[reportArgumentType]
            if output_type == "np":
                media = hdr_video
            else:
                import numpy as np
                from PIL import Image

                media = [Image.fromarray((linear_to_srgb(frame) * 255.0).astype(np.uint8)) for frame in hdr_video]
        else:
            video_processor = getattr(self.pipe, "video_processor", None)
            if video_processor is None:
                video_processor = self.pipe.hdr_video_processor
            media = video_processor.postprocess_video(video, output_type=output_type)[0]

        return media  # type: ignore[reportReturnType]

    def _decode_audio_on_cpu(self, audio_latents: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Run the audio VAE and vocoder on CPU in fp32, then restore them to ``device``.

        MPS rejects convolutions with more than 65536 output channels, which the vocoder's
        grouped ``ConvTranspose1d`` upsampling hits on longer clips.
        """
        import torch  # type: ignore[reportMissingImports]

        audio_vae = self.pipe.audio_vae
        vocoder = self.pipe.vocoder
        audio_vae_dtype = audio_vae.dtype
        vocoder_dtype = vocoder.dtype

        audio_vae.to(device="cpu", dtype=torch.float32)
        vocoder.to(device="cpu", dtype=torch.float32)
        try:
            with torch.no_grad():
                audio_latents = audio_latents.to(device="cpu", dtype=torch.float32)
                generated_mel_spectrograms = audio_vae.decode(audio_latents, return_dict=False)[0]
                audio = vocoder(generated_mel_spectrograms)
        finally:
            audio_vae.to(device=device, dtype=audio_vae_dtype)
            vocoder.to(device=device, dtype=vocoder_dtype)
        return audio

    @override
    def decode_latent(self, latent: LatentArtifact, output_type: DecodeOutputType = "pil") -> DecodeResult:
        import numpy as np
        import torch  # type: ignore[reportMissingImports]

        device, dtype = self._get_device_and_type()
        latents = latent.to_torch(device=device, dtype=torch.float32)

        audio_latents = self._read_audio_latents(latent)

        if self.pipe.vae.config.timestep_conditioning:
            timestep = torch.zeros(latents.shape[0], device=device, dtype=dtype)
        else:
            timestep = None

        latents = self.pipe._denormalize_latents(
            latents,
            self.pipe.vae.latents_mean,
            self.pipe.vae.latents_std,
            self.pipe.vae.config.scaling_factor,
        )
        latents = latents.to(device=device, dtype=dtype)

        with torch.no_grad():
            video = self.pipe.vae.decode(latents, timestep, return_dict=False)[0]

        audio: torch.Tensor | None = None
        audio_sample_rate: int | None = None
        if audio_latents is not None:
            audio_sample_rate = self.pipe.vocoder.config.output_sampling_rate

        frames: Image | list[Image] | np.ndarray = self._postprocess_video_output(video, latent, output_type)

        if (
            frames is None
            or (isinstance(frames, np.ndarray) and frames.size == 0)
            or (isinstance(frames, list) and not frames)
        ):
            raise ValueError("Failed to decode video frames.")

        if audio_latents is None:
            logger.debug(
                "%s: decoding video only because the latent carries no audio latents in driver meta.",
                self.driver_namespace,
            )
            return DecodeResult(media=frames)

        if device.type == "mps":
            audio = self._decode_audio_on_cpu(audio_latents, device)
        else:
            with torch.no_grad():
                audio_latents = audio_latents.to(device=device, dtype=self.pipe.audio_vae.dtype)
                generated_mel_spectrograms = self.pipe.audio_vae.decode(audio_latents, return_dict=False)[0]
                audio = self.pipe.vocoder(generated_mel_spectrograms)
        return DecodeResult(
            media=frames,
            audio=audio,
            audio_sample_rate=audio_sample_rate,
        )

    @override
    def encode_media(self, media: ImageMedia | VideoMedia, generator_state: GeneratorState) -> LatentArtifact:
        """Encode an image or video as an LTX2 video latent (5-D tensor [B, C, T, H, W])."""
        import torch  # type: ignore[reportMissingImports]
        from PIL.Image import Image

        if isinstance(media, ImageMedia):
            if not isinstance(media.image, Image):
                raise TypeError(f"{self.driver_namespace}: Expected a PIL Image, got {type(media.image).__name__}.")
            frames = [media.image.convert("RGB")]
        else:
            frames = media.frames
        device, dtype = self._get_device_and_type()

        video_tensor = self.pipe.video_processor.preprocess_video(frames)
        video_tensor = video_tensor.to(device=device, dtype=self.pipe.vae.dtype)

        generator = generator_state.to_generator()
        with torch.no_grad():
            frame_latents = []
            for vid in video_tensor:
                encoded = self.pipe.vae.encode(vid.unsqueeze(0))
                if hasattr(encoded, "latent_dist"):
                    latent = encoded.latent_dist.sample(generator=generator)
                elif hasattr(encoded, "latents"):
                    latent = encoded.latents
                else:
                    raise ValueError(
                        f"VAE encode output for '{self.pipe.__class__.__name__}' has no latent_dist or latents attribute."
                    )
                frame_latents.append(latent)

        latents = torch.cat(frame_latents, dim=0).to(dtype)
        latents = self.pipe._normalize_latents(
            latents,
            self.pipe.vae.latents_mean,
            self.pipe.vae.latents_std,
            self.pipe.vae.config.scaling_factor,
        )
        return self._make_latent_artifact(latents, source_shape=media.source_shape)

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
        import torch  # type: ignore[reportMissingImports]

        kwargs = self._update_args_for_distilled_pipeline(kwargs)
        num_inference_steps = kwargs.pop("num_inference_steps", num_inference_steps)
        kwargs["num_frames"] = latent.source_shape[-3]

        kwargs.update(
            num_inference_steps=num_inference_steps,
            generator_state=generator_state,
            callback=callback,
            start_step=start_step,
            end_step=end_step,
            return_fully_denoised=return_fully_denoised,
        )

        has_masked_latent = kwargs.get("_masked_latent_artifact") is not None
        if has_masked_latent and self.is_hdr_lora_active:
            raise NotImplementedError("LTX2 HDR IC-LoRA does not support masked denoising yet.")
        if has_masked_latent and (self._IC_LORA_REFERENCE_KEY in kwargs or MediaGenConditioningKey.OUTPUT in kwargs):
            # The condition pipelines default to noise_scale=1.0, which would replace the prepared masked latents with
            # fresh noise. The driver has already noised them for the step they resume at.
            kwargs.setdefault("noise_scale", 0.0)

        if self.is_hdr_lora_active:
            return self._denoise_with_hdr_lora(latent, **kwargs)

        if self._IC_LORA_REFERENCE_KEY in kwargs:
            return self._denoise_with_ic_lora(latent, **kwargs)

        kwargs.pop("text_embeddings_path", None)
        kwargs = self._set_default_kwargs(kwargs)

        if MediaGenConditioningKey.OUTPUT in kwargs:
            return self._denoise_with_video_gen_conditioning(latent, **kwargs)

        audio_latents = self._read_audio_latents(latent)
        if audio_latents is not None:
            device, _ = self._get_device_and_type()
            kwargs["audio_latents"] = audio_latents.to(device=device, dtype=torch.float32)

        result = super().denoise_latent(latent, **kwargs)
        return self._stamp_pipeline_class(result, self.pipe.__class__.__name__)

    def _stamp_pipeline_class(self, artifact: LatentArtifact, pipeline_class_name: str) -> LatentArtifact:
        """Return a copy of ``artifact`` whose driver-namespaced meta records ``pipeline_class_name``."""
        return self._make_latent_artifact(
            artifact.to_torch(),
            source_shape=artifact.source_shape,
            upstream=artifact,
            meta={self._PIPELINE_CLASS_META_KEY: pipeline_class_name},
        )

    # ------------------------------------------------------------------
    # Helpers for various denoise paths (base, HDR-LoRA, IC-LoRA, video-gen-conditioning)
    # ------------------------------------------------------------------

    @staticmethod
    def _set_default_kwargs(original_kwargs: dict[str, Any]) -> dict[str, Any]:
        kwargs = original_kwargs.copy()
        ## set some default values if not in kwargs
        kwargs.setdefault("spatio_temporal_guidance_blocks", [28])
        kwargs.setdefault("guidance_rescale", 0.7)
        kwargs.setdefault("audio_guidance_rescale", 0.7)

        kwargs.setdefault("modality_scale", 3.0)
        kwargs.setdefault("audio_modality_scale", 3.0)

        kwargs.setdefault("stg_scale", 1.0)
        kwargs.setdefault("audio_stg_scale", 1.0)

        kwargs.setdefault("guidance_scale", 3.0)
        kwargs.setdefault("audio_guidance_scale", 3.0)
        kwargs.setdefault("use_cross_timestep", True)
        return kwargs

    @staticmethod
    def _distilled_sigmas(use_stage_2: bool) -> list[float]:
        from diffusers.pipelines.ltx2.utils import (  # type: ignore[reportMissingImports]
            DISTILLED_SIGMA_VALUES,
            STAGE_2_DISTILLED_SIGMA_VALUES,
        )

        if use_stage_2:
            return STAGE_2_DISTILLED_SIGMA_VALUES
        return DISTILLED_SIGMA_VALUES

    @staticmethod
    def _update_args_for_distilled_pipeline(original_kwargs: dict[str, Any]) -> dict[str, Any]:

        kwargs = original_kwargs.copy()
        if "use_stage_2" in kwargs:
            use_stage_2 = kwargs.pop("use_stage_2")
            kwargs["sigmas"] = LTX2PipelineDriver._distilled_sigmas(use_stage_2)
            if use_stage_2:
                kwargs["noise_scale"] = kwargs["sigmas"][0]
            kwargs["num_inference_steps"] = len(kwargs["sigmas"])
        return kwargs

    def _run_denoise_with_pipe_variant(
        self,
        latent: LatentArtifact | InpaintMaskArtifact,
        target_class: type[DiffusionPipeline],
        **kwargs: Any,
    ) -> LatentArtifact:
        torch_dtype = LTX2PipelineDriver._get_torch_type(self.pipe)
        variant_pipe = create_pipe_variant(self.pipe, target_class, torch_dtype=torch_dtype)

        original_pipe = self._pipe
        try:
            self._pipe = variant_pipe
            result = super().denoise_latent(latent, **kwargs)
        finally:
            self._pipe = original_pipe
        return self._stamp_pipeline_class(result, target_class.__name__)

    # ------------------------------------------------------------------
    # Generic video gen conditioning support (for pipelines without LoRA adapters, or with fused LoRAs)
    # ------------------------------------------------------------------

    def _denoise_with_video_gen_conditioning(
        self, latent: LatentArtifact | InpaintMaskArtifact, **kwargs: Any
    ) -> LatentArtifact:
        from diffusers.pipelines.ltx2.pipeline_ltx2_condition import (  # type: ignore[reportMissingImports]
            LTX2ConditionPipeline,
        )

        media_gen_conditioning_payloads = normalize_to_payloads(kwargs.pop(MediaGenConditioningKey.OUTPUT))
        temporal_ratio = getattr(self.pipe.vae, "temporal_compression_ratio", 8)
        pixel_num_frames = latent.source_shape[-3]
        conditions = self._build_video_conditions_from_payloads(
            media_gen_conditioning_payloads, pixel_num_frames, temporal_ratio
        )

        if not conditions:
            msg = "Failed to build LTX2 video conditioning because no valid conditioning entries were provided."
            raise ValueError(msg)

        kwargs["conditions"] = conditions
        return self._run_denoise_with_pipe_variant(latent, LTX2ConditionPipeline, **kwargs)

    def _build_video_conditions_from_payloads(
        self,
        payloads: list[MediaGenConditioningPayload] | None,
        pixel_num_frames: int,
        temporal_ratio: int,
    ) -> list[LTX2VideoCondition]:
        """Build ``LTX2VideoCondition`` objects from conditioning payloads."""
        from diffusers.pipelines.ltx2.pipeline_ltx2_condition import (  # type: ignore[reportMissingImports]
            LTX2VideoCondition,
        )

        conditions: list[LTX2VideoCondition] = []
        if payloads is None:
            return conditions
        for payload in payloads:
            if payload.mode is ConditioningMode.VIDEO:
                entry = payload.entries[0]
                frames = resolve_conditioning_video(entry.artifact)
                pixel_frame_index = resolve_frame_index(entry.frame_index, pixel_num_frames)
                index = pixel_frame_index_to_latent_index(pixel_frame_index, temporal_ratio, pixel_num_frames)
                conditions.append(LTX2VideoCondition(frames=frames, index=index, strength=entry.strength))
            elif payload.mode is ConditioningMode.IMAGE:
                if not payload.entries:
                    msg = "Failed to build LTX2 video conditioning because the images list is empty."
                    raise ValueError(msg)
                for entry in payload.entries:
                    pixel_frame_index = resolve_frame_index(entry.frame_index, pixel_num_frames)
                    latent_index = pixel_frame_index_to_latent_index(
                        pixel_frame_index, temporal_ratio, pixel_num_frames
                    )
                    image = resolve_conditioning_image(entry.artifact)
                    conditions.append(
                        LTX2VideoCondition(
                            frames=image,
                            index=latent_index,
                            strength=entry.strength,
                        )
                    )
            else:
                msg = f"Failed to build LTX2 video conditioning because mode '{payload.mode.value}' is unsupported."
                raise ValueError(msg)
        return conditions

    # ------------------------------------------------------------------
    # HDR IC-LoRA support
    # ------------------------------------------------------------------

    def _denoise_with_hdr_lora(self, latent: LatentArtifact | InpaintMaskArtifact, **kwargs: Any) -> LatentArtifact:
        from diffusers.pipelines.ltx2.pipeline_ltx2_hdr_lora import (  # type: ignore[reportMissingImports]
            LTX2HDRPipeline,
        )

        logger.info("LTX2: HDR IC-LoRA path active — denoising with LTX2HDRPipeline.")
        media_gen_conditioning_payloads = normalize_to_payloads(kwargs.pop(self._IC_LORA_REFERENCE_KEY, None))
        kwargs.pop(MediaGenConditioningKey.OUTPUT, None)
        text_embeddings_path = kwargs.pop("text_embeddings_path", "")
        target_height = latent.source_shape[-2]
        target_width = latent.source_shape[-1]
        reference_conditions = self._build_hdr_reference_conditions(
            media_gen_conditioning_payloads, target_height, target_width, latent.source_shape[-3]
        )
        reference_conditions = _fit_hdr_references_to_shared_length(reference_conditions)
        kwargs = self._set_default_kwargs_hdr(kwargs)

        if text_embeddings_path:
            logger.info(f"LTX2: loading HDR text embeddings from '{text_embeddings_path}' for conditioning.")
            video_context, audio_context = self._load_hdr_text_embeddings(str(text_embeddings_path))
            kwargs["prompt"] = None
            kwargs["negative_prompt"] = None
            kwargs["connector_video_embeds"] = video_context
            kwargs["connector_audio_embeds"] = audio_context

        logger.info("LTX2: calling HDR pipeline: LTX2HDRPipeline")
        kwargs["reference_conditions"] = reference_conditions
        return self._run_denoise_with_pipe_variant(latent, LTX2HDRPipeline, **kwargs)

    @staticmethod
    def _set_default_kwargs_hdr(original_kwargs: dict[str, Any]) -> dict[str, Any]:
        """Defaults for the `LTX2HDRPipeline` code path.

        The HDR pipeline has no audio inputs and its example uses `guidance_scale=1.0` and
        `stg_scale=0.0`. We also strip any audio-only kwargs that may have been set by the
        caller because `LTX2HDRPipeline.__call__` does not accept them.
        """
        kwargs = {k: v for k, v in original_kwargs.items() if not k.startswith("audio_")}
        kwargs.setdefault("guidance_scale", 1.0)
        kwargs.setdefault("stg_scale", 0.0)
        kwargs.setdefault("spatio_temporal_guidance_blocks", [28])
        kwargs.setdefault("modality_scale", 1.0)
        kwargs.setdefault("guidance_rescale", 0.0)
        return kwargs

    def _load_hdr_text_embeddings(self, text_embeddings_path: str) -> tuple[torch.Tensor, torch.Tensor]:
        from safetensors import safe_open  # type: ignore[reportMissingImports]

        canonical_path = canonicalize_for_io(text_embeddings_path)
        if not canonical_path.exists():
            raise ValueError(
                "Attempted to load HDR text embeddings. Failed because the embedding file "
                f"'{canonical_path}' does not exist."
            )

        device, _ = self._get_device_and_type()
        try:
            with safe_open(canonical_path, framework="pt", device=str(device)) as embedding_file:
                video_context = embedding_file.get_tensor("video_context")
                audio_context = embedding_file.get_tensor("audio_context")
        except KeyError as err:
            raise ValueError(
                "Attempted to load HDR text embeddings. Failed because the safetensors file "
                f"'{canonical_path}' is missing required tensor '{err.args[0]}'. Expected 'video_context' and 'audio_context'."
            ) from err

        video_context = video_context.to(device=device)
        audio_context = audio_context.to(device=device)

        return video_context, audio_context

    def _build_hdr_reference_conditions(
        self,
        media_gen_conditioning_payloads: list[MediaGenConditioningPayload] | None,
        target_height: int,
        target_width: int,
        num_frames: int,
    ) -> list[LTX2HDRReferenceCondition]:
        from diffusers.pipelines.ltx2.pipeline_ltx2_hdr_lora import (  # type: ignore[reportMissingImports]
            LTX2HDRReferenceCondition,
        )

        if not media_gen_conditioning_payloads:
            msg = "Failed to build LTX2 HDR conditioning because no conditioning was provided."
            raise ValueError(msg)

        temporal_ratio = getattr(self.pipe.vae, "temporal_compression_ratio", 8)
        reference_conditions: list[LTX2HDRReferenceCondition] = []
        for payload in media_gen_conditioning_payloads:
            if payload.mode is ConditioningMode.VIDEO:
                entry = payload.entries[0]
                frames = resolve_conditioning_video(entry.artifact)
                frames = resize_frames_scale_to_fill(frames, target_height, target_width)
                frames = _fit_reference_frame_count(frames, num_frames, temporal_ratio)
                reference_conditions.append(LTX2HDRReferenceCondition(frames=frames, strength=entry.strength))
                continue

            if payload.mode is ConditioningMode.IMAGE:
                for entry in payload.entries:
                    image = resolve_conditioning_image(entry.artifact)
                    image = resize_frames_scale_to_fill([image], target_height, target_width)[0]
                    reference_conditions.append(LTX2HDRReferenceCondition(frames=image, strength=entry.strength))
                continue

            msg = f"Failed to build LTX2 HDR conditioning because mode '{payload.mode.value}' is unsupported."
            raise ValueError(msg)

        return reference_conditions

    # ------------------------------------------------------------------
    # IC-LoRA support (non-HDR)
    # ------------------------------------------------------------------

    def _denoise_with_ic_lora(self, latent: LatentArtifact | InpaintMaskArtifact, **kwargs: Any) -> LatentArtifact:
        from diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora import (  # type: ignore[reportMissingImports]
            LTX2InContextPipeline,
        )

        logger.info("LTX2: IC-LoRA path active - denoising with LTX2InContextPipeline.")
        ref_payloads = normalize_to_payloads(kwargs.pop(self._IC_LORA_REFERENCE_KEY, None))
        temporal_ratio = getattr(self.pipe.vae, "temporal_compression_ratio", 8)
        pixel_num_frames = latent.source_shape[-3]
        reference_conditions = self._build_ic_reference_conditions(ref_payloads, pixel_num_frames, temporal_ratio)

        frame_payloads = normalize_to_payloads(kwargs.pop(MediaGenConditioningKey.OUTPUT, None))
        if frame_payloads is not None:
            conditions = self._build_video_conditions_from_payloads(frame_payloads, pixel_num_frames, temporal_ratio)
            if conditions:
                kwargs["conditions"] = conditions

        kwargs = self._set_default_kwargs(kwargs)

        if reference_conditions:
            kwargs["reference_conditions"] = reference_conditions

        if "reference_downscale_factor" not in kwargs:
            inferred = self._infer_reference_downscale_factor_from_loras()
            if inferred is not None:
                logger.info(
                    "LTX2: reference_downscale_factor not provided; using value %d from LoRA safetensors metadata.",
                    inferred,
                )
                kwargs["reference_downscale_factor"] = inferred

        logger.info("LTX2: calling IC-LoRA pipeline: LTX2InContextPipeline")
        return self._run_denoise_with_pipe_variant(latent, LTX2InContextPipeline, **kwargs)

    def _build_ic_reference_conditions(
        self,
        media_gen_conditioning_payloads: list[MediaGenConditioningPayload] | None,
        num_frames: int,
        temporal_ratio: int,
    ) -> list[LTX2ReferenceCondition]:
        from diffusers.pipelines.ltx2.pipeline_ltx2_ic_lora import (  # type: ignore[reportMissingImports]
            LTX2ReferenceCondition,
        )

        if media_gen_conditioning_payloads is None:
            return []

        reference_conditions: list[LTX2ReferenceCondition] = []
        for payload in media_gen_conditioning_payloads:
            if payload.mode is ConditioningMode.VIDEO:
                entry = payload.entries[0]
                frames = resolve_conditioning_video(entry.artifact)
                frames = _fit_reference_frame_count(frames, num_frames, temporal_ratio)
                reference_conditions.append(LTX2ReferenceCondition(frames=frames, strength=entry.strength))
                continue

            if payload.mode is ConditioningMode.IMAGE:
                for entry in payload.entries:
                    image = resolve_conditioning_image(entry.artifact)
                    reference_conditions.append(LTX2ReferenceCondition(frames=image, strength=entry.strength))
                continue

            msg = f"Failed to build LTX2 IC-LoRA conditioning because mode '{payload.mode.value}' is unsupported."
            raise ValueError(msg)

        return reference_conditions
