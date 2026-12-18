"""MiniMax-H3 driver: joint video + audio generation from a Modular-Diffusers-only integration.

MiniMax-H3 is the first model in this library with no ``DiffusionPipeline`` half, so this driver
owns the denoise loop instead of delegating to ``super().denoise_latent()``. That is what
``base_driver.denoise_latent`` asks for when it sees a ``ModularPipeline``.

Owning the loop is what makes partial denoise, live preview and mid-run cancellation available here
even though HunyuanVideo 1.5 (whose loop is sealed inside diffusers) cannot offer the latter two.

Two latent streams share one public artifact: the video latent is the artifact's tensor, and the
audio latent rides in this driver's namespaced ``meta`` sub-bag. Nodes that rebuild meta from
scratch (Empty Latent, save/load) drop the audio. Nodes that transform video latents while
preserving metadata intentionally retain the existing soundtrack, allowing users to keep it when
performing video-only latent edits.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, ClassVar, cast, override

from diffusers.modular_pipelines.minimax_h3.denoise import (  # type: ignore[reportMissingImports]
    MiniMaxH3DenoiseLoopWrapper,
    MiniMaxH3LoopDenoiser,
    MiniMaxH3LoopSchedulerStep,
)
from diffusers.modular_pipelines.minimax_h3.encoders import (  # type: ignore[reportMissingImports]
    MiniMaxH3Ref2VAReferenceEncoderStep,
)
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (  # type: ignore[reportMissingImports]  # type: ignore[reportMissingImports]
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_MAX_ASPECT_RATIO,
    MINIMAX_H3_MIN_ASPECT_RATIO,
    MiniMaxH3ModularPipeline,
    align_num_frames,
    audio_latent_num_frames,
    video_latent_num_frames,
)
from diffusers.modular_pipelines.minimax_h3.references import (  # type: ignore[reportMissingImports]
    MiniMaxH3VideoReference,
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
    VideoMedia,
    read_driver_meta,
)
from modular_diffusion_nodes_library.memory_family import MemoryFamily
from modular_diffusion_nodes_library.misc.schedule_utils import preserved_scheduler_state
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_payload import (
    normalize_to_payloads,
)
from modular_diffusion_nodes_library.utils.audio_utils import resample_waveform
from modular_diffusion_nodes_library.utils.conditioning_utils import (
    ConditioningMode,
    MediaGenConditioningKey,
    resolve_conditioning_image,
    resolve_frame_index,
)
from modular_diffusion_nodes_library.utils.dimension_alignment import DimensionAlignmentResult
from modular_diffusion_nodes_library.utils.torch_utils import no_grad

if TYPE_CHECKING:
    import numpy as np  # type: ignore[reportMissingImports]
    import torch  # type: ignore[reportMissingImports]
    from diffusers.modular_pipelines.modular_pipeline_utils import (
        InputParam,  # type: ignore[reportMissingImports]
        OutputParam,  # type: ignore[reportMissingImports]
    )

logger = logging.getLogger("modular_diffusers_nodes_library")

#: Key under which the audio latent rides in this driver's namespaced ``meta`` sub-bag.
AUDIO_LATENTS_META_KEY = "audio_latents"

#: Valid ``num_frames`` values must satisfy two independent constraints:
#:   1. Chunk alignment: the video VAE only encodes counts of the form ``17 * n + 5``.
#:   2. Duration window: at MiniMax-H3's fixed 24 fps, the resulting duration must fall within
#:      its 5-15 s generation window.
#: 124 (5.167 s, n=7) is the smallest ``17 * n + 5`` value whose duration is >= 5 s; 345
#: (14.375 s, n=20) is the largest whose duration is <= 15 s. The next aligned value up, 362
#: (n=21), is 15.083 s and falls outside the window, which upstream rejects.
MIN_REQUESTABLE_NUM_FRAMES = 124
MAX_REQUESTABLE_NUM_FRAMES = 345


def _unpack_video_rows(
    rows: torch.Tensor,
    components: MiniMaxH3ModularPipeline,
    *,
    num_condition_video_rows: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
) -> torch.Tensor:
    """Turn denoised video rows back into an unpacked 5-D latent, dropping conditioning rows.

    Used only for the step-end preview: it needs the public 5-D shape mid-loop, before
    ``MiniMaxH3AfterDenoiseStep`` (which does this same reshape for the final output) has run.
    Reimplements the video half of ``MiniMaxH3AfterDenoiseStep.__call__``
    (``diffusers/modular_pipelines/minimax_h3/decoders.py``) rather than calling it directly, since
    that block also reshapes the audio stream and mutates ``block_state`` in place, which the
    mid-loop preview must not touch.
    """
    patch_t, patch_h, patch_w = components.patch_size
    channels = components.vae_latent_channels
    kept = rows[num_condition_video_rows:]
    kept = kept.reshape(
        -1,
        num_latent_frames // patch_t,
        latent_height // patch_h,
        latent_width // patch_w,
        channels,
        patch_t,
        patch_h,
        patch_w,
    )
    kept = kept.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return kept.reshape(-1, channels, num_latent_frames, latent_height, latent_width).contiguous()


class _MiniMaxH3PrepareNoiseStep(ModularPipelineBlocks):
    """Draw the video and audio noise, leaving the video latent unpacked.

    Upstream's ``MiniMaxH3PrepareLatentsStep`` returns patchified rows, which the public latent
    surface forbids. This draws the same two tensors in the same order — video then audio, which is
    what the request generator reproduces — and returns the video one as a 5-D latent.
    """

    model_name = "minimax-h3"

    @property
    def inputs(self) -> list[InputParam]:
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            InputParam,
        )

        return [
            InputParam("num_latent_frames", required=True),
            InputParam("latent_height", required=True),
            InputParam("latent_width", required=True),
            InputParam("num_audio_latents", required=True),
            InputParam("generator"),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            OutputParam,
        )

        return [
            OutputParam(
                "latents",
                type_hint=torch.Tensor,
                description="Unpacked video noise of shape (1, C, num_latent_frames, latent_height, latent_width).",
            ),
            OutputParam(
                "audio_latents",
                type_hint=torch.Tensor,
                description="Audio noise of shape (2, audio_latent_channels, num_audio_latents).",
            ),
        ]

    @no_grad
    def __call__(
        self, components: MiniMaxH3ModularPipeline, state: PipelineState
    ) -> tuple[MiniMaxH3ModularPipeline, PipelineState]:
        import torch  # type: ignore[reportMissingImports]
        from diffusers.utils.torch_utils import randn_tensor  # type: ignore[reportMissingImports]

        block_state = cast(Any, self.get_block_state(state))
        device = components._execution_device

        block_state.latents = randn_tensor(
            (
                1,
                components.vae_latent_channels,
                block_state.num_latent_frames,
                block_state.latent_height,
                block_state.latent_width,
            ),
            generator=block_state.generator,
            device=device,
            dtype=torch.float32,
        )
        # Drawn in row layout upstream, then reshaped to the (2, C, N) shape `prepare_latents`
        # accepts back, so the generator sees the same draw either way.
        audio_rows = randn_tensor(
            (block_state.num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS, components.audio_latent_channels),
            generator=block_state.generator,
            device=device,
            dtype=torch.float32,
        )
        block_state.audio_latents = audio_rows.reshape(
            MINIMAX_H3_AUDIO_CHANNELS, block_state.num_audio_latents, components.audio_latent_channels
        ).permute(0, 2, 1)

        self.set_block_state(state, block_state)
        return components, state


class _MiniMaxH3AddNoiseStep(ModularPipelineBlocks):
    """Noise the video and audio latents to the schedule point at ``start_step``."""

    model_name = "minimax-h3"

    @property
    def inputs(self) -> list[InputParam]:
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            InputParam,
        )

        return [
            InputParam("latents", required=True),
            InputParam("noise", required=True),
            InputParam("audio_latents"),
            InputParam("audio_noise"),
            InputParam("num_inference_steps", required=True),
            InputParam("start_step", required=True),
        ]

    @property
    def intermediate_outputs(self) -> list[OutputParam]:
        import torch  # type: ignore[reportMissingImports]
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            OutputParam,
        )

        return [
            OutputParam("noisy_latents", type_hint=torch.Tensor, description="Video latents noised to start_step."),
            OutputParam(
                "noisy_audio_latents",
                type_hint=torch.Tensor,
                description="Audio latents noised to start_step, or None when there is no soundtrack.",
            ),
        ]

    @no_grad
    def __call__(
        self, components: MiniMaxH3ModularPipeline, state: PipelineState
    ) -> tuple[MiniMaxH3ModularPipeline, PipelineState]:
        block_state = cast(Any, self.get_block_state(state))
        device = components._execution_device

        with preserved_scheduler_state(components.scheduler), preserved_scheduler_state(components.audio_scheduler):
            components.scheduler.set_timesteps(block_state.num_inference_steps, device=device)
            components.audio_scheduler.set_timesteps(block_state.num_inference_steps, device=device)
            timesteps = components.scheduler.timesteps
            audio_timesteps = components.audio_scheduler.timesteps
            if len(timesteps) != len(audio_timesteps):
                raise RuntimeError(
                    "The MiniMax-H3 video and audio schedulers produced schedules of different lengths "
                    f"({len(timesteps)} and {len(audio_timesteps)}). This is a pipeline configuration error."
                )
            timestep_index = min(block_state.start_step, len(timesteps) - 1)
            block_state.noisy_latents = components.scheduler.scale_noise(
                block_state.latents, timesteps[timestep_index], block_state.noise
            )
            block_state.noisy_audio_latents = None
            if block_state.audio_latents is not None:
                block_state.noisy_audio_latents = components.audio_scheduler.scale_noise(
                    block_state.audio_latents, audio_timesteps[timestep_index], block_state.audio_noise
                )

        self.set_block_state(state, block_state)
        return components, state


class _MiniMaxH3CallbackDenoiseStep(MiniMaxH3DenoiseLoopWrapper):
    """``MiniMaxH3DenoiseStep`` plus partial denoise, a step-end callback and an interrupt break.

    ``block_classes`` / ``block_names`` are re-declared rather than inherited because
    ``LoopSequentialPipelineBlocks.__init__`` builds ``sub_blocks`` from them.
    """

    block_classes: ClassVar[list[type]] = [MiniMaxH3LoopDenoiser, MiniMaxH3LoopSchedulerStep]
    block_names: ClassVar[list[str]] = ["denoiser", "update"]

    #: Assigned per-instance after construction. A block's ``__init__`` takes no arguments and its
    #: signature is introspected for config, so these must not become constructor kwargs.
    callback: Any = None
    start_step: int = 0
    end_step: int = -1

    @property
    def description(self) -> str:
        return (
            "Runs the MiniMax-H3 denoising loop over an optional step window, with a step-end "
            "callback and cancellation support."
        )

    @property
    def loop_inputs(self) -> list[InputParam]:
        # The video geometry is not part of upstream's loop contract, but the step-end preview needs
        # it to unpack the in-flight rows into the public latent shape.
        from diffusers.modular_pipelines.modular_pipeline_utils import (  # type: ignore[reportMissingImports]
            InputParam,
        )

        return [
            *super().loop_inputs,
            InputParam("num_latent_frames", required=True),
            InputParam("latent_height", required=True),
            InputParam("latent_width", required=True),
        ]

    def _resolve_window(self, num_steps: int) -> tuple[int, int]:
        """Clamp the requested step window against the schedule's real length.

        ``num_inference_steps`` counts sigma grid points including the terminal zero, so the
        schedule drives one fewer model evaluation than the UI number. ``end_step`` equal to the UI
        value is therefore normal and must clamp rather than raise.
        """
        if self.start_step < 0:
            raise ValueError(f"start_step must be non-negative, got {self.start_step}.")
        if self.end_step != -1 and self.start_step >= self.end_step:
            raise ValueError(f"start_step must be less than end_step, got {self.start_step} and {self.end_step}.")

        begin = min(self.start_step, num_steps - 1)
        if self.end_step == -1:
            end = num_steps
        else:
            end = min(max(self.end_step, begin + 1), num_steps)
        return begin, end

    @no_grad
    def __call__(
        self, components: MiniMaxH3ModularPipeline, state: PipelineState
    ) -> tuple[MiniMaxH3ModularPipeline, PipelineState]:
        block_state = cast(Any, self.get_block_state(state))

        if len(block_state.audio_timesteps) != len(block_state.timesteps):
            raise ValueError(
                f"MiniMax-H3's video and audio schedules must have equal length, got "
                f"{len(block_state.timesteps)} and {len(block_state.audio_timesteps)}."
            )

        begin, end = self._resolve_window(len(block_state.timesteps))
        # Slice all three per-step arrays by the identical window. The scheduler step block indexes
        # audio_timesteps[i] and row_timestep_plan[i] with the loop counter over the sliced
        # timesteps, so a shared window is what keeps video and audio in lockstep.
        block_state.timesteps = block_state.timesteps[begin:end]
        block_state.audio_timesteps = block_state.audio_timesteps[begin:end]
        block_state.row_timestep_plan = block_state.row_timestep_plan[begin:end]

        # The schedulers' own sigma grids stay whole: step() needs sigmas[i + 1], and
        # index_for_timestep searches the unsliced timesteps, so slicing either would desynchronize
        # them. set_begin_index pins where in the whole grid this window starts, and MUST run after
        # the set_timesteps block, which resets it to None.
        components.scheduler.set_begin_index(begin)
        components.audio_scheduler.set_begin_index(begin)

        with self.progress_bar(total=len(block_state.timesteps)) as progress_bar:  # pyright: ignore[reportCallIssue]
            for i, t in enumerate(block_state.timesteps):
                components, block_state = cast(Any, self.loop_step(components, block_state, i=i, t=t))
                progress_bar.update()
                if self.callback is not None:
                    # The loop works in packed rows, but the framework feeds this straight back into
                    # decode_latent for the live preview, which expects the public 5-D shape.
                    # The return value is deliberately discarded: the callback returns {} on its
                    # normal path, and merging that would clobber the loop's latents.
                    preview_latents = _unpack_video_rows(
                        block_state.latents,
                        components,
                        num_condition_video_rows=block_state.num_condition_video_rows,
                        num_latent_frames=block_state.num_latent_frames,
                        latent_height=block_state.latent_height,
                        latent_width=block_state.latent_width,
                    )
                    self.callback(components, i, t, {"latents": preview_latents})
                if getattr(components, "_interrupt", False):
                    break
        self.set_block_state(state, block_state)
        return components, state


def _fit_frame_count(frames: np.ndarray, num_frames: int) -> np.ndarray:
    """Cut or pad ``(T, H, W, 3)`` frames to ``num_frames``; padding repeats the last frame."""
    import numpy as np

    if num_frames <= len(frames):
        return frames[:num_frames]
    return np.concatenate([frames, np.repeat(frames[-1:], num_frames - len(frames), axis=0)])


class MiniMaxH3LatentPipelineDriver(LatentPipelineDriver):
    memory_family: ClassVar[MemoryFamily | None] = MemoryFamily.VIDEO_DIT_JOINT_SDPA
    produces_video: ClassVar[bool] = True
    # MiniMax-H3 generates at a fixed 24 fps; any other rate desynchronizes the soundtrack.
    video_fps: ClassVar[int] = MINIMAX_H3_FPS

    @property
    @override
    def modular_pipe(self) -> ModularPipeline:
        # self._pipe already IS the modular pipeline. The base implementation would round-trip
        # `update_components(**pipe.components)`, which drops the load spec of any component lacking
        # a _diffusers_load_id and re-registers everything with the ComponentsManager that owns this
        # model's CPU-offload hooks.
        return cast(ModularPipeline, self._pipe)

    @override
    def _create_modular_pipe(self) -> ModularPipeline:
        return cast(ModularPipeline, self._pipe)

    @classmethod
    @override
    def can_make_control_pipe_from_standard(cls, control_net_model_lists: list[str] | str | None) -> bool:
        return False

    # ------------------------------------------------------------------
    # Dimension-alignment validation
    # ------------------------------------------------------------------

    @override
    def _get_spatial_alignment(self) -> int:
        return cast(MiniMaxH3ModularPipeline, self.modular_pipe).canvas_multiple

    @override
    def align_dimensions(self, height: int, width: int, num_frames: int | None = None) -> DimensionAlignmentResult:
        pipe = cast(MiniMaxH3ModularPipeline, self.modular_pipe)
        spatial_alignment = self._get_spatial_alignment()
        aligned_h = self._ceil_to_alignment(height, spatial_alignment)
        aligned_w = self._ceil_to_alignment(width, spatial_alignment)

        # Aspect ratio next: grow whichever axis is deficient (never shrink) so the suggestion stays
        # the largest canvas MiniMax-H3 will accept for the other, user-requested axis.
        ratio = aligned_w / aligned_h
        if ratio > MINIMAX_H3_MAX_ASPECT_RATIO:
            aligned_h = self._ceil_to_alignment(math.ceil(aligned_w / MINIMAX_H3_MAX_ASPECT_RATIO), spatial_alignment)
        elif ratio < MINIMAX_H3_MIN_ASPECT_RATIO:
            aligned_w = self._ceil_to_alignment(math.ceil(aligned_h * MINIMAX_H3_MIN_ASPECT_RATIO), spatial_alignment)

        # Pixel budget last: this is the one axis where "the maximum of what the pipeline suggests"
        # means shrinking, since there is no larger canvas that still fits the budget. Scale both
        # axes down together to preserve the now-valid ratio, then floor (not ceil) to the alignment
        # so the result never creeps back over the budget.
        max_pixels = pipe.config.canvas_max_pixels  # type: ignore[reportAttributeAccessIssue]
        if aligned_h * aligned_w > max_pixels:
            scale = (max_pixels / (aligned_h * aligned_w)) ** 0.5
            aligned_h = max(spatial_alignment, int(aligned_h * scale) // spatial_alignment * spatial_alignment)
            aligned_w = max(spatial_alignment, int(aligned_w * scale) // spatial_alignment * spatial_alignment)

        aligned_frames = num_frames
        if num_frames is not None:
            # Clamp into the requestable range first so the aligned value this returns is always
            # itself a valid frame count. `align_num_frames` only rounds up to the next 17n+5 value
            # with no notion of the 5-15s window, so an out-of-range input (e.g. 346, which rounds to
            # 362) would otherwise "align" to a value that's still invalid.
            clamped_frames = min(max(num_frames, MIN_REQUESTABLE_NUM_FRAMES), MAX_REQUESTABLE_NUM_FRAMES)
            aligned_frames = align_num_frames(clamped_frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)

        return DimensionAlignmentResult(aligned_h, aligned_w, aligned_frames, None)

    @override
    def validate_dimensions(self, height: int, width: int, num_frames: int | None = None) -> list[str]:
        messages: list[str] = []
        pipe = cast(MiniMaxH3ModularPipeline, self.modular_pipe)
        spatial_alignment = self._get_spatial_alignment()
        aligned = self.align_dimensions(height, width, num_frames)

        if num_frames is not None:
            # Range check first: only once num_frames is inside the requestable range is a
            # 17n+5 rounding suggestion meaningful. Checking chunk-alignment first can suggest an
            # equally out-of-range value (346 "rounds to" 362, which is also invalid) instead of
            # telling the user the actual problem.
            if num_frames < MIN_REQUESTABLE_NUM_FRAMES or num_frames > MAX_REQUESTABLE_NUM_FRAMES:
                messages.append(
                    f"num_frames={num_frames} is invalid: MiniMax-H3 generates between "
                    f"{pipe.min_duration:g} and {pipe.max_duration:g} seconds at {MINIMAX_H3_FPS} fps. "
                    f"Set num_frames between {MIN_REQUESTABLE_NUM_FRAMES} and {MAX_REQUESTABLE_NUM_FRAMES}."
                )
            else:
                aligned_frames = align_num_frames(num_frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)
                if num_frames != aligned_frames:
                    messages.append(
                        f"num_frames={num_frames} is invalid: must be of the form "
                        f"{pipe.vae_frames_per_chunk} * n + {pipe.vae_latents_per_chunk}. "
                        f"Suggested value: {aligned_frames}."
                    )

        # Ratio and pixel-budget checks only make sense once height/width are already spatially
        # aligned, mirroring the order `align_dimensions` applies its own corrections in.
        height_aligned = height % spatial_alignment == 0
        width_aligned = width % spatial_alignment == 0
        if not height_aligned:
            messages.append(
                f"height={height} is invalid: must be divisible by {spatial_alignment}. "
                f"Suggested value: {aligned.height}."
            )
        if not width_aligned:
            messages.append(
                f"width={width} is invalid: must be divisible by {spatial_alignment}. Suggested value: {aligned.width}."
            )

        max_pixels = pipe.config.canvas_max_pixels  # type: ignore[reportAttributeAccessIssue]
        if height_aligned and width_aligned:
            ratio = width / height
            if not MINIMAX_H3_MIN_ASPECT_RATIO <= ratio <= MINIMAX_H3_MAX_ASPECT_RATIO:
                messages.append(
                    f"{width}x{height} (ratio {ratio:g}) is invalid: MiniMax-H3 supports aspect ratios from "
                    f"1:4 to 4:1. Suggested value: {aligned.width}x{aligned.height}."
                )
            elif height * width > max_pixels:
                messages.append(
                    f"{width}x{height} ({height * width} pixels) is invalid: MiniMax-H3 generates at most "
                    f"{max_pixels} pixels. Suggested value: {aligned.width}x{aligned.height}."
                )

        return messages

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def _latent_geometry(self, source_shape: tuple[int, ...]) -> dict[str, int]:
        """Latent-space dimensions for a pixel-space ``source_shape`` of (..., T, H, W).

        ``source_shape`` comes from the latent, which is the single source of truth for what gets
        denoised, so it is validated here rather than in the runtime parameters: the Create Noise
        Latents node owns these dimensions and has no MiniMax-H3-specific validation hook.
        """
        pipe = cast(MiniMaxH3ModularPipeline, self.modular_pipe)
        height, width = source_shape[-2], source_shape[-1]
        requested_num_frames = source_shape[-3]

        # height/width/num_frames are validated up front by validate_dimensions/align_dimensions
        # (multiple-of-32, aspect ratio, pixel budget, and 17n+5 frame alignment). This is a
        # defensive backstop for latents that reached denoise without going through that path.
        messages = self.validate_dimensions(height, width, requested_num_frames)
        if messages:
            raise ValueError(
                f"{self.driver_namespace}: Attempted to size a MiniMax-H3 request. Failed because " + " ".join(messages)
            )

        num_frames = align_num_frames(requested_num_frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)
        duration = num_frames / MINIMAX_H3_FPS
        if not self.modular_pipe.min_duration <= duration <= self.modular_pipe.max_duration:
            raise ValueError(
                f"{self.driver_namespace}: Attempted to size a MiniMax-H3 request. Failed with "
                f"num_frames={requested_num_frames} because it snaps up to {num_frames} frames "
                f"({duration:.3f} s at {MINIMAX_H3_FPS} fps), outside the "
                f"{self.modular_pipe.min_duration:g}-{self.modular_pipe.max_duration:g} s window MiniMax-H3 "
                f"generates. Set num_frames between {MIN_REQUESTABLE_NUM_FRAMES} and "
                f"{MAX_REQUESTABLE_NUM_FRAMES} on the node that created this latent."
            )

        compression = pipe.vae_spatial_compression_ratio
        return {
            "num_frames": num_frames,
            "num_latent_frames": video_latent_num_frames(
                num_frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk
            ),
            "latent_height": height // compression,
            "latent_width": width // compression,
            "num_audio_latents": audio_latent_num_frames(num_frames),
        }

    def _read_audio_latents(self, latent: LatentArtifact) -> torch.Tensor | None:
        """Return the artifact's audio latent, or ``None`` when it carries none."""
        return read_driver_meta(latent, AUDIO_LATENTS_META_KEY, self.driver_namespace)

    def _run_blocks(self, blocks: Any, **kwargs: Any) -> PipelineState:
        """Run ``blocks`` over one shared ``PipelineState`` and return it.

        Deliberately not ``_call_block``, for two reasons. It builds a fresh state per call, so a
        multi-block prefix would lose every intermediate. And it runs under ``inference_mode``,
        which mints inference tensors: legal to mutate in place *within* that scope, but the
        scheduler step mutates ``latents`` in a later call than the one that created them, and
        in-place mutation of an inference tensor outside ``inference_mode`` raises. ``no_grad``
        produces ordinary tensors and avoids the whole class of problem.
        """
        import torch  # type: ignore[reportMissingImports]

        state = PipelineState()
        for param in blocks.inputs:
            if param.name in kwargs:
                state.set(param.name, kwargs[param.name], param.kwargs_type)
        with torch.no_grad():
            _, state = blocks(self.modular_pipe, state)
        return state

    # ------------------------------------------------------------------
    # Public latent surface
    # ------------------------------------------------------------------

    @override
    def create_noise_latent(self, source_shape: tuple[int, ...], generator_state: GeneratorState) -> LatentArtifact:
        import torch  # type: ignore[reportMissingImports]

        generator = generator_state.to_generator()
        geometry = self._latent_geometry(source_shape)
        state = self._run_blocks(
            _MiniMaxH3PrepareNoiseStep(),
            num_latent_frames=geometry["num_latent_frames"],
            latent_height=geometry["latent_height"],
            latent_width=geometry["latent_width"],
            num_audio_latents=geometry["num_audio_latents"],
            generator=generator,
        )
        latents = self._get_required(state.values, "latents", torch.Tensor)
        audio_latents = self._get_required(state.values, "audio_latents", torch.Tensor)
        return self._make_latent_artifact(
            latents,
            source_shape=source_shape,
            meta={
                AUDIO_LATENTS_META_KEY: audio_latents,
                **GeneratorState.from_generator(generator).as_meta(),
            },
        )

    @override
    def decode_latent(self, latent: LatentArtifact, output_type: DecodeOutputType = "pil") -> DecodeResult:
        """Decode the video, and its soundtrack when the artifact still carries the audio latent."""
        import torch  # type: ignore[reportMissingImports]

        pipe = cast(MiniMaxH3ModularPipeline, self.modular_pipe)
        device, _ = self._get_device_and_type()
        self._latent_geometry(latent.source_shape)  # validates the latent's shape before decoding it

        latents = latent.to_torch(device=device, dtype=torch.float32)

        audio_latents = self._read_audio_latents(latent)

        video_state = self._run_blocks(
            pipe.blocks.sub_blocks["decode"].sub_blocks["video"],
            latents=latents,
            output_type=output_type,
        )
        video_output = self._get_decoded_media(video_state.values, "videos", output_type, is_video=True)
        video_frames = video_output.media

        # The live-preview path decodes a latent it rebuilt without meta, so a missing soundtrack is
        # normal there and must not raise. Debug rather than warning because that path decodes once
        # per denoise step. A missing soundtrack is represented by a DecodeResult without audio.
        if audio_latents is None:
            logger.debug(
                "%s: decoding video only because the latent carries no audio latents in driver meta.",
                self.driver_namespace,
            )
            return DecodeResult(media=video_frames)

        audio_state = self._run_blocks(
            pipe.blocks.sub_blocks["decode"].sub_blocks["audio"],
            audio_latents=audio_latents.to(device=device, dtype=torch.float32),
        )
        audio = self._get_required(audio_state.values, "audio", torch.Tensor)
        audio_sample_rate = self._get_required(audio_state.values, "sampling_rate", int)
        return DecodeResult(media=video_frames, audio=audio, audio_sample_rate=audio_sample_rate)

    @override
    def encode_media(self, media: ImageMedia | VideoMedia, generator_state: GeneratorState) -> LatentArtifact:
        import numpy as np
        import torch  # type: ignore[reportMissingImports]
        from griptape_nodes.exe_types.core_types import NodeError

        if isinstance(media, ImageMedia):
            raise NodeError(f"{self.driver_namespace} supports video encoding only. Connect a video to 'Input Video'.")

        pipe = cast(MiniMaxH3ModularPipeline, self.modular_pipe)
        frames = np.stack([np.asarray(frame.convert("RGB")) for frame in media.frames])
        _, height, width, _ = frames.shape
        # The frame count snap_dimensions reports (clamped into 124-345, then 17n+5), so the latent is one that
        # decode and denoise accept. Without this a short or long clip encodes to a count they reject.
        num_frames = cast(int, self.align_dimensions(height, width, len(frames)).num_frames)
        frames = _fit_frame_count(frames, num_frames)

        audio = None
        audio_sample_rate = None
        if media.audio is not None:
            audio = self._prepare_audio(media.audio, media.audio_sample_rate, num_frames)
            audio_sample_rate = pipe.audio_sampling_rate

        # Skips the ref2va setup step on purpose: it resamples to 24 fps and resizes onto its own canvas,
        # and the source video must be encoded as it is.
        reference = MiniMaxH3VideoReference(
            frames=frames, fps=float(MINIMAX_H3_FPS), audio=audio, sample_rate=audio_sample_rate
        )
        output = self._call_block(MiniMaxH3Ref2VAReferenceEncoderStep(), normalized_references=[reference])
        video_latents = output["condition_latents"][0].to(dtype=torch.float32)
        meta: dict[str, Any] = {}
        if audio is not None:
            # The block returns channel-major rows of shape (2 * N, C); the driver stores (2, C, N).
            rows = output["audio_condition_latents"][0]
            meta[AUDIO_LATENTS_META_KEY] = rows.reshape(2, -1, rows.shape[-1]).transpose(1, 2).contiguous()
        else:
            logger.warning(
                "Minimax-H3: video has no audio track. Denoising from a nonzero start step without audio is not supported; "
                "start at step 0 to generate a new soundtrack.",
            )

        source_shape = (1, 3, num_frames, height, width)
        return self._make_latent_artifact(video_latents, source_shape=source_shape, meta=meta)

    def _prepare_audio(self, waveform: torch.Tensor, sample_rate: int | None, num_frames: int) -> torch.Tensor:
        """Return the soundtrack as stereo at the audio VAE's rate, sized to the video's ``num_frames``."""
        import torch  # type: ignore[reportMissingImports]
        import torch.nn.functional as functional
        from griptape_nodes.exe_types.core_types import NodeError

        if sample_rate is None:
            raise NodeError(
                f"{self.driver_namespace} needs the input video's soundtrack sample rate. Re-import the video."
            )
        if waveform.shape[0] not in (1, 2):
            raise NodeError(
                f"The input video's soundtrack has {waveform.shape[0]} channels. MiniMax-H3 accepts mono or stereo audio."
            )

        pipe = cast(MiniMaxH3ModularPipeline, self.modular_pipe)
        stereo = waveform.to(dtype=torch.float32).expand(2, -1).contiguous()
        audio = resample_waveform(stereo, sample_rate, pipe.audio_sampling_rate)

        target_samples = audio_latent_num_frames(num_frames) * pipe.audio_vae.hop_length
        return functional.pad(audio, (0, max(0, target_samples - audio.shape[-1])))[..., :target_samples]

    @override
    def add_noise_to_latent(
        self,
        latent: LatentArtifact,
        generator_state: GeneratorState,
        num_inference_steps: int,
        start_step: int,
    ) -> LatentArtifact:
        import torch  # type: ignore[reportMissingImports]
        from griptape_nodes.exe_types.core_types import NodeError

        if num_inference_steps < 2:
            raise NodeError(
                f"'Number of Inference Steps' is {num_inference_steps}. MiniMax-H3 requires at least 2 schedule points."
            )

        audio_latents = self._read_audio_latents(latent)
        if audio_latents is None and start_step > 0:
            raise NodeError(
                f"This MiniMax-H3 latent has no audio state for start_step={start_step}. Connect an encoded video "
                "with an audio track or set 'Start Step' to 0 so H3 can create a new soundtrack."
            )
        device, _ = self._get_device_and_type()
        # The same noise Create Noise Latents draws for this seed: video first, then audio in upstream's row layout.
        # It is built from the latent's recorded dimensions, so it is also what the latent's tensors must match.
        noise = self.create_noise_latent(latent.source_shape, generator_state)
        video_noise = noise.to_torch(device=device, dtype=torch.float32)
        audio_noise = self._get_required(noise.meta[self.driver_namespace], AUDIO_LATENTS_META_KEY, torch.Tensor)
        video_latents = latent.to_torch(device=device, dtype=torch.float32)
        if video_latents.shape != video_noise.shape:
            raise NodeError(
                f"MiniMax-H3 Video latent is {tuple(video_latents.shape)}, expected {tuple(video_noise.shape)}."
            )
        if audio_latents is not None:
            audio_latents = audio_latents.to(device=device, dtype=torch.float32)
            if audio_latents.shape != audio_noise.shape:
                raise NodeError(
                    f"MiniMax-H3 Audio latent is {tuple(audio_latents.shape)}, expected {tuple(audio_noise.shape)}."
                )

        state = self._run_blocks(
            _MiniMaxH3AddNoiseStep(),
            latents=video_latents,
            noise=video_noise,
            audio_latents=audio_latents,
            audio_noise=audio_noise.to(device=device, dtype=torch.float32),
            num_inference_steps=num_inference_steps,
            start_step=start_step,
        )
        noised_video = self._get_required(state.values, "noisy_latents", torch.Tensor)
        # Only the fields this step replaces. `upstream=latent` carries the rest of the driver's meta forward.
        meta: dict[str, Any] = {}
        noised_audio = state.values.get("noisy_audio_latents")
        if noised_audio is not None:
            meta[AUDIO_LATENTS_META_KEY] = noised_audio
        meta.update((GeneratorState.from_artifact(noise) or generator_state).as_meta())

        return self._make_latent_artifact(
            noised_video,
            source_shape=latent.source_shape,
            upstream=latent,
            meta=meta,
        )

    # ------------------------------------------------------------------
    # Denoise
    # ------------------------------------------------------------------

    def _resolve_keyframes(self, kwargs: dict[str, Any], num_frames: int) -> None:
        """Translate a Reference Media payload into ``image`` / ``last_image`` kwargs."""
        payloads = normalize_to_payloads(kwargs.pop(MediaGenConditioningKey.OUTPUT, None))
        if payloads is None:
            return

        for payload in payloads:
            if payload.mode is not ConditioningMode.IMAGE:
                raise ValueError(
                    f"Attempted to build MiniMax-H3 keyframe conditioning. Failed with mode "
                    f"'{payload.mode.value}' because only image payloads are supported."
                )
            for entry in payload.entries:
                image = resolve_conditioning_image(entry.artifact)
                frame_index = resolve_frame_index(entry.frame_index, num_frames)
                if frame_index == 0:
                    kwargs["image"] = image
                elif frame_index in (-1, num_frames - 1):
                    kwargs["last_image"] = image
                else:
                    raise ValueError(
                        f"Attempted to build MiniMax-H3 keyframe conditioning. Failed with "
                        f"frame_index={frame_index} because only the first frame (0) and the last "
                        f"({num_frames - 1} or -1) are supported."
                    )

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
        from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import (  # type: ignore[reportMissingImports]
            MiniMaxH3CoreDenoiseStep,
            MiniMaxH3FL2VACoreDenoiseStep,
        )

        if isinstance(latent, InpaintMaskArtifact):
            raise NotImplementedError(f"{self.driver_namespace} does not support inpainting.")
        if return_fully_denoised:
            # Reaching the terminal sigma from a truncated window would step the schedulers past
            # the window while their sigma grids stay whole, pairing each step with the wrong sigma.
            raise NotImplementedError(
                f"{self.driver_namespace} does not support 'return_fully_denoised' because "
                f"MiniMax-H3's two schedulers cannot express a non-contiguous schedule."
            )

        pipe = cast(MiniMaxH3ModularPipeline, self.modular_pipe)
        device, _ = self._get_device_and_type()
        source_shape = latent.source_shape
        geometry = self._latent_geometry(source_shape)

        update_kwargs = kwargs.copy()
        # The latent's own shape is what gets denoised, so it dictates the geometry outright. These
        # are assigned rather than merged: a layout built for different dimensions than the latent
        # tensor either crashes deep in attention or, when the row counts happen to collide,
        # silently produces garbage. Nothing upstream of here is allowed to disagree.
        update_kwargs["num_frames"] = geometry["num_frames"]
        update_kwargs["height"] = source_shape[-2]
        update_kwargs["width"] = source_shape[-1]
        self._resolve_keyframes(update_kwargs, geometry["num_frames"])

        generator = update_kwargs.pop("generator", generator_state.to_generator())
        video_latents_in = latent.to_torch(device=device, dtype=torch.float32)
        audio_latents = self._read_audio_latents(latent)
        if audio_latents is None and start_step > 0:
            # Upstream draws fresh audio noise when none is supplied, but with a begin index set
            # both schedulers would step that pure noise as if it were already partly denoised,
            # yielding a garbled soundtrack that this run would then stamp as validly paired.
            raise ValueError(
                f"{self.driver_namespace}: Attempted to resume a MiniMax-H3 denoise at step "
                f"{start_step}. Failed because the input latent carries no audio latent, so the "
                f"soundtrack would restart from pure noise mid-schedule. Chain partial denoise "
                f"directly from a previous Generate Latent run."
            )
        if audio_latents is not None:
            audio_latents = audio_latents.to(device=device, dtype=torch.float32)

        is_fl2va = "image" in update_kwargs or "last_image" in update_kwargs
        core_denoise_cls = MiniMaxH3FL2VACoreDenoiseStep if is_fl2va else MiniMaxH3CoreDenoiseStep
        inner_blocks = dict(core_denoise_cls().sub_blocks)
        denoise_step = _MiniMaxH3CallbackDenoiseStep()
        denoise_step.callback = callback
        denoise_step.start_step = start_step
        denoise_step.end_step = end_step
        inner_blocks["denoise"] = denoise_step
        denoise_bundle = SequentialPipelineBlocks.from_blocks_dict(inner_blocks)

        outer_blocks = {
            "before_encode": pipe.blocks.sub_blocks["before_encode"],
            "text_encoder": pipe.blocks.sub_blocks["text_encoder"],
            "vae_encoder": pipe.blocks.sub_blocks["vae_encoder"],
            "denoise": denoise_bundle,
        }
        blocks = SequentialPipelineBlocks.from_blocks_dict(outer_blocks)

        # The framework signals cancellation by setting `_interrupt` on the pipe, but only when the
        # attribute already exists — and ModularPipeline has none. The pipe is cached across runs,
        # so a leaked True would break the next run at step 0.
        pipe._interrupt = False  # type: ignore[reportAttributeAccessIssue]
        try:
            state = self._run_blocks(
                blocks,
                latents=video_latents_in,
                audio_latents=audio_latents,
                num_inference_steps=num_inference_steps,
                generator=generator,
                **update_kwargs,
            )
        finally:
            pipe._interrupt = False  # type: ignore[reportAttributeAccessIssue]

        video_latents = self._get_required(state.values, "latents", torch.Tensor)
        audio_out = self._get_required(state.values, "audio_latents", torch.Tensor)

        return self._make_latent_artifact(
            video_latents,
            source_shape=source_shape,
            upstream=latent,
            meta={
                AUDIO_LATENTS_META_KEY: audio_out,
                **GeneratorState.from_generator(generator).as_meta(),
            },
        )
