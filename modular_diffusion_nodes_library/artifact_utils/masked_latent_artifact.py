from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Any

from griptape.artifacts.blob_artifact import BlobArtifact
from griptape_nodes.serialization.values import ValueEncodeError, register_value_codec

from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact

if TYPE_CHECKING:
    import torch  # type: ignore[reportMissingImports]
    from PIL.Image import Image


@register_value_codec
class MaskedLatentArtifact(BlobArtifact):
    """In-process bundle of an encoded source latent and its mask.

    Carries a latent and either a single image mask or video mask frames between nodes
    within a single process. Only the empty setup placeholder is serializable; the
    engine's output parameter must be marked serializable=False.
    """

    def __init__(
        self,
        mask: Image | tuple[Image, ...] | None = None,
        source_latent: LatentArtifact | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if source_latent is not None:
            artifact_meta = dict(source_latent.meta)
        else:
            artifact_meta = {}
        if meta is not None:
            artifact_meta.update(meta)
        super().__init__(value=b"", meta=artifact_meta)
        self._mask = mask
        self._source_latent = source_latent

    @property
    def mime_type(self) -> str:
        return "application/octet-stream"

    @property
    def mask(self) -> Image | tuple[Image, ...] | None:
        return self._mask

    @property
    def source_latent(self) -> LatentArtifact | None:
        return self._source_latent

    @property
    def source_shape(self) -> tuple[int, ...]:
        if self._source_latent is None:
            return ()
        return self._source_latent.source_shape

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.meta or {})

    def to_torch(
        self,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self._source_latent is None:
            raise ValueError("MaskedLatentArtifact has no source_latent to convert to torch.")
        return self._source_latent.to_torch(device=device, dtype=dtype)

    def to_mask_tensor(self, device: str | torch.device | None = None) -> torch.Tensor:
        """Convert the stored image or video mask to a raw single-channel pixel-space tensor.

        Returns [1, 1, H, W] for an image mask and [1, 1, T, H, W] for video mask frames. Fitting it to the latent
        grid needs the VAE's temporal alignment, which only the latent driver knows (see ``prepare_latent_mask``).
        """
        import numpy as np
        import torch  # type: ignore[reportMissingImports]

        if self._source_latent is None:
            raise ValueError("MaskedLatentArtifact has no source_latent to shape its mask tensor.")
        if self._mask is None:
            raise ValueError("MaskedLatentArtifact has no mask to convert to a tensor.")

        latent_shape = self._source_latent.shape
        if len(latent_shape) not in (4, 5):
            raise ValueError(
                f"MaskedLatentArtifact source latent must be a 4-D image or 5-D video tensor, got shape {latent_shape}."
            )

        if isinstance(self._mask, tuple):
            if len(latent_shape) != 5:
                raise ValueError(
                    f"Attempted to convert video mask frames for a latent with shape {latent_shape} because video masks "
                    "require a 5-D video latent."
                )
            if not self._mask:
                raise ValueError("Attempted to convert video mask frames because the mask contains no frames.")
            mask_frames = self._mask
        else:
            mask_frames = (self._mask,)

        mask_arrays = [np.array(frame.convert("L"), dtype=np.float32) / 255.0 for frame in mask_frames]
        mask_tensor = torch.from_numpy(np.stack(mask_arrays))[None, None]
        if not isinstance(self._mask, tuple):
            # A single image mask has no frame axis: [1, 1, 1, H, W] -> [1, 1, H, W].
            mask_tensor = mask_tensor[:, :, 0]

        return mask_tensor.to(device=device)

    def to_state(self) -> dict[str, Any]:
        if self._source_latent is not None:
            msg = (
                f"Attempted to send {self!r} to another process. Failed because its source latent is held in "
                "the process that encoded it and cannot be sent as data."
            )
            raise ValueEncodeError(msg)
        if self._mask is not None:
            msg = (
                f"Attempted to send {self!r} to another process. Failed because its mask is held in "
                "the process that processed it and cannot be sent as data."
            )
            raise ValueEncodeError(msg)

        return {"meta": self.meta}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> MaskedLatentArtifact:
        return cls(meta=state["meta"])

    def __bool__(self) -> bool:
        # The blob value is always empty, so truthiness follows the source latent like LatentArtifact does.
        return self._source_latent is not None

    def __reduce__(self) -> Any:
        raise pickle.PicklingError("MaskedLatentArtifact is an in-process-only type and should not be serialized.")

    def __repr__(self) -> str:
        mask_size = None
        if isinstance(self._mask, tuple):
            mask_size = [frame.size for frame in self._mask]
        elif self._mask is not None:
            mask_size = self._mask.size
        latent_shape = None
        if self._source_latent is not None:
            latent_shape = self._source_latent.shape
        return f"MaskedLatentArtifact(mask_size={mask_size}, source_latent={latent_shape})"
