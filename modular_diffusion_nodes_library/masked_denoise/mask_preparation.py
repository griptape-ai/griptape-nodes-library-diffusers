from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import torch  # type: ignore[reportMissingImports]

logger = logging.getLogger("modular_diffusers_nodes_library")


def prepare_latent_mask(
    pixel_mask: torch.Tensor,
    latent_shape: tuple[int, ...],
    temporal_compression_ratio: int | None = None,
    pool_mode: Literal["mean", "max"] = "mean",
) -> torch.Tensor:
    """Resize a pixel-space mask to the image or causal video latent grid."""
    import torch.nn.functional as functional  # type: ignore[reportMissingImports]

    if len(latent_shape) not in (4, 5):
        raise ValueError(
            f"Attempted to prepare a latent mask. Failed with latent_shape={latent_shape} "
            "because it must be an image or video latent shape."
        )
    if pixel_mask.ndim not in (4, 5) or pixel_mask.shape[1] != 1:
        raise ValueError(
            f"Attempted to prepare a latent mask. Failed with pixel_mask shape={tuple(pixel_mask.shape)} "
            "because it must be a single-channel [B, 1, H, W] image or [B, 1, T, H, W] video mask."
        )
    if len(latent_shape) == 4 and pixel_mask.ndim != 4:
        raise ValueError(
            f"Attempted to prepare an image latent mask. Failed with pixel_mask shape={tuple(pixel_mask.shape)} "
            "because a video mask requires a video latent."
        )
    if len(latent_shape) == 5 and temporal_compression_ratio is None:
        raise ValueError("Attempted to prepare a video latent mask. Failed because temporal alignment is not provided.")

    if len(latent_shape) == 4:
        resized_mask = functional.interpolate(
            pixel_mask,
            size=latent_shape[-2:],
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        latent_mask = resized_mask.expand(latent_shape[0], latent_shape[1], *latent_shape[-2:])
    else:
        if temporal_compression_ratio is None:
            raise ValueError(
                "Attempted to prepare a video latent mask. Failed because temporal alignment is not provided."
            )
        temporal_ratio = temporal_compression_ratio
        if pixel_mask.ndim == 4:
            target_pixel_frames = (latent_shape[2] - 1) * temporal_ratio + 1
            pixel_mask = pixel_mask.unsqueeze(2).expand(
                pixel_mask.shape[0], 1, target_pixel_frames, pixel_mask.shape[-2], pixel_mask.shape[-1]
            )
        latent_mask = prepare_causal_3d_latent_mask(
            pixel_mask,
            latent_shape,
            temporal_ratio,
            pool_mode,
        )

    return latent_mask


def prepare_causal_3d_latent_mask(
    pixel_mask: torch.Tensor,
    latent_shape: tuple[int, ...],
    temporal_compression_ratio: int,
    pool_mode: Literal["mean", "max"] = "max",
) -> torch.Tensor:
    """Fit a pixel-space [B, 1, T, H, W] mask to a causal video latent grid."""
    import torch  # type: ignore[reportMissingImports]
    import torch.nn.functional as functional  # type: ignore[reportMissingImports]

    if pixel_mask.ndim != 5 or pixel_mask.shape[1] != 1:
        raise ValueError(
            f"Attempted to prepare a causal video mask. Failed with pixel_mask shape={tuple(pixel_mask.shape)} "
            "because it must be [B, 1, T, H, W]."
        )
    if len(latent_shape) != 5:
        raise ValueError(
            f"Attempted to prepare a causal video mask. Failed with latent_shape={latent_shape} "
            "because it must be a 5-D video latent shape."
        )
    if temporal_compression_ratio < 1:
        raise ValueError(
            f"Attempted to prepare a causal video mask. Failed with temporal_compression_ratio="
            f"{temporal_compression_ratio} because it must be positive."
        )
    if pool_mode not in ("mean", "max"):
        raise ValueError(f"Attempted to prepare a causal video mask. Failed with pool_mode={pool_mode!r}.")

    latent_frames, latent_height, latent_width = latent_shape[2:]
    expected_pixel_frames = (latent_frames - 1) * temporal_compression_ratio + 1
    actual_pixel_frames = pixel_mask.shape[2]
    if actual_pixel_frames != expected_pixel_frames:
        logger.warning(
            "Fitting video mask from %d to %d pixel frames to match the causal latent grid "
            "(temporal compression ratio %d).",
            actual_pixel_frames,
            expected_pixel_frames,
            temporal_compression_ratio,
        )
        if actual_pixel_frames > expected_pixel_frames:
            pixel_mask = pixel_mask[:, :, :expected_pixel_frames]
        else:
            padding = pixel_mask[:, :, -1:].expand(
                pixel_mask.shape[0],
                1,
                expected_pixel_frames - actual_pixel_frames,
                pixel_mask.shape[3],
                pixel_mask.shape[4],
            )
            pixel_mask = torch.cat((pixel_mask, padding), dim=2)

    first_frame = functional.interpolate(
        pixel_mask[:, :, 0], size=(latent_height, latent_width), mode="area"
    ).unsqueeze(2)

    if latent_frames > 1:
        grouped_frames = pixel_mask[:, :, 1:].reshape(
            pixel_mask.shape[0],
            1,
            latent_frames - 1,
            temporal_compression_ratio,
            pixel_mask.shape[3],
            pixel_mask.shape[4],
        )
        if pool_mode == "mean":
            pooled_frames = grouped_frames.mean(dim=3)
        else:
            pooled_frames = grouped_frames.amax(dim=3)
        spatial_frames = pooled_frames.permute(0, 2, 1, 3, 4).reshape(
            pixel_mask.shape[0] * (latent_frames - 1), 1, pixel_mask.shape[3], pixel_mask.shape[4]
        )
        spatial_frames = functional.interpolate(spatial_frames, size=(latent_height, latent_width), mode="area")
        pooled_frames = spatial_frames.reshape(
            pixel_mask.shape[0], latent_frames - 1, 1, latent_height, latent_width
        ).permute(0, 2, 1, 3, 4)
        latent_mask = torch.cat((first_frame, pooled_frames), dim=2)
    else:
        latent_mask = first_frame

    return latent_mask.expand(latent_shape[0], latent_shape[1], latent_frames, latent_height, latent_width)
