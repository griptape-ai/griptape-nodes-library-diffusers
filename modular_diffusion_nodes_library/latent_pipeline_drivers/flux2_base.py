from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, ClassVar, override

from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
from modular_diffusion_nodes_library.latent_pipeline_drivers.base_driver import LatentPipelineDriver
from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_types import (
    DecodeOutputType,
    DecodeResult,
    GeneratorState,
    ImageMedia,
    MaskMedia,
    VideoMedia,
)
from modular_diffusion_nodes_library.masked_denoise.driver_integration import (
    CallbackLatentContext,
    PreparedCallbackLatent,
)
from modular_diffusion_nodes_library.memory_family import MemoryFamily
from modular_diffusion_nodes_library.utils.dimension_alignment import DimensionAlignmentResult

if TYPE_CHECKING:
    import torch  # type: ignore[reportMissingImports]
    from diffusers.modular_pipelines.modular_pipeline import ModularPipeline  # type: ignore[reportMissingImports]
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]


logger = logging.getLogger("modular_diffusers_nodes_library")


class Flux2BaseLatentPipelineDriver(LatentPipelineDriver):
    memory_family: ClassVar[MemoryFamily | None] = MemoryFamily.IMAGE_DIT_SDPA

    def __init__(self, pipe: DiffusionPipeline):
        super().__init__(pipe)

    @override
    def _prepare_callback_latent(  # noqa: ARG002
        self, latents: torch.Tensor, context: CallbackLatentContext
    ) -> PreparedCallbackLatent:
        """Pack ``[B, C, H, W]`` to the ``[B, H*W, C]`` tokens the pipeline passes to its step callback."""
        if latents.ndim == 3:
            prepared = PreparedCallbackLatent(latents=latents)
        else:
            batch_size, num_channels, height, width = latents.shape
            prepared = PreparedCallbackLatent(
                latents=latents.reshape(batch_size, num_channels, height * width).permute(0, 2, 1)
            )
        return prepared

    @override
    def _get_spatial_alignment(self) -> int:
        return self.pipe.image_processor.vae_scale_factor

    @override
    def align_dimensions(self, height: int, width: int, num_frames: int | None = None) -> DimensionAlignmentResult:
        """Flux2 internally resizes images to a <=1024² area and rounds both sides down to 32px multiples."""
        adjusted_h = height
        adjusted_w = width

        max_area = 1024 * 1024
        if adjusted_h * adjusted_w > max_area:
            scale = math.sqrt(max_area / (adjusted_h * adjusted_w))
            adjusted_h = int(adjusted_h * scale)
            adjusted_w = int(adjusted_w * scale)

        multiple_of = self._get_spatial_alignment() * 2
        adjusted_h = (adjusted_h // multiple_of) * multiple_of
        adjusted_w = (adjusted_w // multiple_of) * multiple_of

        adjusted_h = max(multiple_of, adjusted_h)
        adjusted_w = max(multiple_of, adjusted_w)
        return DimensionAlignmentResult(adjusted_h, adjusted_w, num_frames, None)

    @override
    def validate_dimensions(self, height: int, width: int, num_frames: int | None = None) -> list[str]:
        aligned = self.align_dimensions(height, width, num_frames)
        messages: list[str] = []
        if height != aligned.height or width != aligned.width:
            messages.append(
                f"height={height}, width={width} do not match Flux2's internally processed dimensions. "
                f"Suggested values: height={aligned.height}, width={aligned.width}."
            )
        return messages

    @classmethod
    @override
    def can_make_control_pipe_from_standard(cls, control_net_model_lists: list[str] | str | None) -> bool:
        return False

    @override
    def _create_modular_pipe(self) -> ModularPipeline:
        from diffusers.modular_pipelines.flux2.modular_blocks_flux2 import (
            Flux2AutoBlocks,  # type: ignore[reportMissingImports]
        )

        return Flux2AutoBlocks().init_pipeline()

    @override
    def create_noise_latent(self, source_shape: tuple[int, ...], generator_state: GeneratorState) -> LatentArtifact:
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.flux2.before_denoise import (  # type: ignore[reportMissingImports]
            Flux2PrepareLatentsStep,
        )
        from diffusers.modular_pipelines.flux2.decoders import (
            Flux2UnpackLatentsStep,  # type: ignore[reportMissingImports]
        )

        device, dtype = self._get_device_and_type()
        height, width = source_shape[-2], source_shape[-1]

        generator = generator_state.to_generator()
        prepare_latents = Flux2PrepareLatentsStep()
        output_state = self._call_block(
            prepare_latents,
            height=height,
            width=width,
            num_images_per_prompt=1,
            generator=generator,
            batch_size=1,
            dtype=dtype,
        )
        packed_latents = output_state.get("latents")
        latent_ids = output_state.get("latent_ids")

        unpack_latents = Flux2UnpackLatentsStep()
        latents_state = self._call_block(unpack_latents, latents=packed_latents, latent_ids=latent_ids)
        latents = self._get_required(latents_state, "latents", torch.Tensor)
        latents = latents.to(device)
        return self._make_latent_artifact(
            latents,
            source_shape=source_shape,
            meta=GeneratorState.from_generator(generator).as_meta(),
        )

    @override
    def decode_latent(self, latent: LatentArtifact, output_type: DecodeOutputType = "pil") -> DecodeResult:
        device, dtype = self._get_device_and_type()
        latents = latent.to_torch(device=device, dtype=dtype)

        decode_block = self.modular_pipe.blocks.sub_blocks["decode"]
        output_state = self._call_block(decode_block, latents=latents, output_type=output_type)

        return self._get_decoded_media(output_state, "images", output_type, is_video=False)

    def _unpack_latents(self, latents: torch.Tensor, height: int, width: int) -> torch.Tensor:
        """Convert packed Flux2 latents ``[B, seq_len, C]`` to ``[B, C, H/vae/2, W/vae/2]``."""
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.flux2.before_denoise import (  # type: ignore[reportMissingImports]
            Flux2PrepareLatentsStep,
        )
        from diffusers.modular_pipelines.flux2.decoders import (
            Flux2UnpackLatentsStep,  # type: ignore[reportMissingImports]
        )

        device, dtype = self._get_device_and_type()
        latents = latents.to(device=device, dtype=dtype)

        id_state = self._call_block(
            Flux2PrepareLatentsStep(),
            height=height,
            width=width,
            num_images_per_prompt=1,
            generator=None,
            batch_size=1,
            dtype=dtype,
        )
        latent_ids = id_state.get("latent_ids")

        unpack_state = self._call_block(Flux2UnpackLatentsStep(), latents=latents, latent_ids=latent_ids)
        return self._get_required(unpack_state, "latents", torch.Tensor)

    @override
    def encode_media(self, media: ImageMedia | VideoMedia, generator_state: GeneratorState) -> LatentArtifact:
        import PIL.Image
        import torch  # type: ignore[reportMissingImports]

        if isinstance(media, VideoMedia):
            raise NotImplementedError(f"'{self.pipe.__class__.__name__}' does not support video.")
        image = media.image
        if isinstance(image, torch.Tensor):
            # Flux2 modular VAE encoder only accepts PIL images
            img_np = image.squeeze(0).permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
            image = PIL.Image.fromarray(img_np)
        else:
            image = image.convert("RGB")
        generator = generator_state.to_generator()
        encode_block = self.modular_pipe.blocks.sub_blocks["vae_encoder"]
        output_state = self._call_block(
            encode_block, image=image, height=image.height, width=image.width, generator=generator
        )
        return self._make_latent_artifact(
            self._get_required(output_state, "image_latents", list)[0], source_shape=media.source_shape
        )

    @override
    def encode_masked_image(
        self, image: ImageMedia, mask: MaskMedia, generator_state: GeneratorState
    ) -> LatentArtifact:
        import PIL.Image
        import torch  # type: ignore[reportMissingImports]
        import torchvision.transforms.functional as TF  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.flux2.encoders import Flux2VaeEncoderStep  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.flux2.inputs import (
            Flux2ProcessImagesInputStep,  # type: ignore[reportMissingImports]
        )

        pil_image = image.image
        if isinstance(pil_image, torch.Tensor):
            img_np = pil_image.squeeze(0).permute(1, 2, 0).clamp(0, 1).mul(255).byte().cpu().numpy()
            pil_image = PIL.Image.fromarray(img_np)
        else:
            pil_image = pil_image.convert("RGB")

        # PIL -> aligned, normalized tensor (multiple-of-32 alignment + <=1024^2 cap).
        pre = self._call_block(Flux2ProcessImagesInputStep(), image=pil_image)
        source_t = self._get_required(pre, "condition_images", list)[0]

        # Resize mask to match the (possibly aligned/cropped) tensor dims.
        aligned_h, aligned_w = source_t.shape[-2:]
        mask_resized = mask.mask.convert("L").resize((aligned_w, aligned_h), PIL.Image.Resampling.NEAREST)
        mask_t = TF.to_tensor(mask_resized)[None]  # (1, 1, H, W), float32 in [0, 1]

        masked_t = source_t * (mask_t < 0.5)

        out = self._call_block(Flux2VaeEncoderStep(), condition_images=[masked_t])
        return self._make_latent_artifact(
            self._get_required(out, "image_latents", list)[0], source_shape=image.source_shape
        )

    @override
    def add_noise_to_latent(
        self,
        latent: LatentArtifact,
        generator_state: GeneratorState,
        num_inference_steps: int,
        start_step: int,
    ) -> LatentArtifact:
        # scale_noise is called manually because diffusers has no modular block for
        # strength-based noise addition. Flux2PrepareLatentsStep only generates or
        # passes through latents without blending noise at a specific timestep.
        # Flux2SetTimestepsStep to handle sigmas, dynamic shifting, and mu computation
        from diffusers.modular_pipelines.flux2.before_denoise import (  # type: ignore[reportMissingImports]
            Flux2SetTimestepsStep,
        )

        device, dtype = self._get_device_and_type()
        source_shape = latent.source_shape
        latents = latent.to_torch(device=device, dtype=dtype)
        set_timesteps = Flux2SetTimestepsStep()
        height, width = source_shape[-2], source_shape[-1]
        timesteps_state = self._call_block(
            set_timesteps, num_inference_steps=num_inference_steps, height=height, width=width
        )
        self.pipe.scheduler._begin_index = None
        timesteps = timesteps_state.get("timesteps")

        if timesteps is None or len(timesteps) == 0:
            raise ValueError("Scheduler timesteps are not set. Cannot add noise to latent.")

        noise_artifact = self.create_noise_latent(source_shape, generator_state)
        noise = noise_artifact.to_torch(device=device, dtype=dtype)
        noise_generator_state = GeneratorState.from_artifact(noise_artifact) or generator_state

        latent_timestep = timesteps[start_step * self.pipe.scheduler.order :][:1]

        noisy_latent = self.pipe.scheduler.scale_noise(latents, latent_timestep, noise)
        return self._make_latent_artifact(
            noisy_latent,
            source_shape=source_shape,
            upstream=latent,
            meta=noise_generator_state.as_meta(),
        )
