from __future__ import annotations

import pytest


def test_ltx2_callback_latents_round_trip_public_layout() -> None:
    torch = pytest.importorskip("torch", reason="Reads real torch tensors; run `make test/exec`.")
    pytest.importorskip("diffusers", reason="Reads real diffusers classes; run `make test/exec`.")

    from modular_diffusion_nodes_library.latent_pipeline_drivers.ltx2 import LTX2PipelineDriver
    from modular_diffusion_nodes_library.masked_denoise.driver_integration import CallbackLatentContext

    class Vae:
        latents_mean = torch.tensor([2.0, -1.0])
        latents_std = torch.tensor([4.0, 2.0])
        spatial_compression_ratio = 1
        temporal_compression_ratio = 1

        class config:
            scaling_factor = 0.5

    class Pipe:
        vae = Vae()
        transformer_spatial_patch_size = 1
        transformer_temporal_patch_size = 1

        @staticmethod
        def _pack_latents(latents, patch_size, patch_size_t):
            return latents.flatten(2).transpose(1, 2)

        @staticmethod
        def _unpack_latents(packed, frames, height, width, patch_size, patch_size_t):
            return packed.transpose(1, 2).reshape(1, 2, frames, height, width)

        @staticmethod
        def _normalize_latents(latents, mean, std, scaling_factor=1.0):
            return (latents - mean.view(1, -1, 1, 1, 1)) * scaling_factor / std.view(1, -1, 1, 1, 1)

        @staticmethod
        def _denormalize_latents(latents, mean, std, scaling_factor=1.0):
            return latents * std.view(1, -1, 1, 1, 1) / scaling_factor + mean.view(1, -1, 1, 1, 1)

    from typing import Any, cast

    driver = LTX2PipelineDriver.__new__(LTX2PipelineDriver)
    driver._pipe = cast(Any, Pipe())
    driver._modular_pipe = None
    public = torch.arange(16, dtype=torch.float32).reshape(1, 2, 2, 2, 2)
    packed_normalized = Pipe._pack_latents(
        Pipe._normalize_latents(public, Vae.latents_mean, Vae.latents_std, 0.5), 1, 1
    )

    context = CallbackLatentContext(source_shape=(1, 3, 2, 2, 2))
    callback_latents = driver._prepare_callback_latent(packed_normalized, context).latents
    source_callback_layout = driver._prepare_callback_latent(public, context).latents
    mask_callback_layout = driver._prepare_callback_latent(torch.ones_like(public), context).latents
    unpacked_source = Pipe._unpack_latents(source_callback_layout, 2, 2, 2, 1, 1)
    unpacked_mask = Pipe._unpack_latents(mask_callback_layout, 2, 2, 2, 1, 1)

    assert callback_latents.shape == packed_normalized.shape
    assert source_callback_layout.shape == packed_normalized.shape
    assert mask_callback_layout.shape == packed_normalized.shape
    assert torch.equal(unpacked_source, public)
    assert torch.all(unpacked_mask == 1)
