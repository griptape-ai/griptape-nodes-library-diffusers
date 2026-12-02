from __future__ import annotations

from typing import Any, cast
from unittest.mock import Mock

import pytest
from griptape.artifacts import ImageUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact
from PIL import Image as PILImage

from modular_diffusion_nodes_library.artifact_utils.latent_artifact import LatentArtifact
from modular_diffusion_nodes_library.nodes.set_latent_mask import SetLatentMaskNode


def _latent(shape: tuple[int, ...], source_shape: tuple[int, ...]) -> LatentArtifact:
    return LatentArtifact(shape=shape, dtype="torch.float32", source_shape=source_shape)


def _node(latent: LatentArtifact, mask: ImageUrlArtifact | VideoUrlArtifact) -> SetLatentMaskNode:
    node = SetLatentMaskNode.__new__(SetLatentMaskNode)
    node.name = "Set Latent Mask"
    node.get_parameter_value = Mock(side_effect={"input_latent": latent, "mask_image": mask}.get)
    return node


def test_video_mask_requires_five_dimensional_video_latent() -> None:
    node = _node(_latent((1, 4, 64, 64), (1, 3, 512, 512)), VideoUrlArtifact("mask.mp4"))

    errors = node.validate_in_execution_environment()

    assert errors is not None
    assert "requires an unpacked 5-D video latent" in str(errors[0])


def test_video_mask_accepts_five_dimensional_video_latent() -> None:
    node = _node(_latent((1, 4, 9, 64, 64), (1, 3, 65, 512, 512)), VideoUrlArtifact("mask.mp4"))

    assert node.validate_in_execution_environment() is None


def test_image_mask_keeps_accepting_image_latent() -> None:
    node = _node(_latent((1, 4, 64, 64), (1, 3, 512, 512)), ImageUrlArtifact("mask.png"))

    assert node.validate_in_execution_environment() is None


def test_video_mask_is_processed_per_frame_and_previews_first_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    source_latent = _latent((1, 4, 2, 4, 4), (1, 3, 9, 32, 32))
    node = _node(source_latent, VideoUrlArtifact("mask.mp4"))
    black = PILImage.new("RGB", (4, 4), (0, 0, 0))
    white = PILImage.new("RGB", (4, 4), (255, 255, 255))
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.nodes.set_latent_mask.load_video_frames_from_url_artifact",
        lambda artifact: [black, white],
    )
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.nodes.set_latent_mask.pil_to_image_artifact",
        lambda image, filename: (image, filename),
    )
    values = {"channel": "red", "invert_mask": False, "grow_shrink": 0, "blur_mask": 0}
    node.get_parameter_value = Mock(
        side_effect=lambda name: values.get(
            name, {"input_latent": source_latent, "mask_image": VideoUrlArtifact("mask.mp4")}.get(name)
        )
    )
    node.set_parameter_value = Mock()
    node.parameter_output_values = cast("Any", {})

    node._encode()

    output_latent = node.parameter_output_values["output_latent"]
    assert isinstance(output_latent.mask, tuple)
    assert len(output_latent.mask) == 2
    assert output_latent.mask[0].getpixel((0, 0)) == 0
    assert output_latent.mask[1].getpixel((0, 0)) == 255
