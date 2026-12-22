from __future__ import annotations

from typing import Any, cast

import pytest
from griptape.artifacts import ImageUrlArtifact
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact

from modular_diffusion_nodes_library.latent_pipeline_drivers.driver_factory import get_driver_class
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_payload import (
    ConditioningInputValue,
    MediaGenConditioningPayload,
)
from modular_diffusion_nodes_library.runtime_parameters.minimax_h3_ref2va_runtime_parameters import (
    MiniMaxH3Ref2VAPipelineRuntimeParameters,
)
from modular_diffusion_nodes_library.runtime_parameters.runtime_params_registry import get_runtime_params_class
from modular_diffusion_nodes_library.standard_parameters.minimax_h3_ref2va_parameters import (
    MiniMaxH3Ref2VAPipelineParameters,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import ConditioningMode


class _ConditioningInput:
    def __init__(self, payloads: list[MediaGenConditioningPayload]):
        self._payloads = payloads

    def validate_in_execution_environment(self) -> None:
        pass

    def get_payloads(self) -> list[MediaGenConditioningPayload]:
        return self._payloads


class _RuntimeParameters:
    def __new__(cls, payloads: list[MediaGenConditioningPayload]) -> MiniMaxH3Ref2VAPipelineRuntimeParameters:
        instance = object.__new__(MiniMaxH3Ref2VAPipelineRuntimeParameters)
        instance._node = cast(Any, type("Node", (), {"name": "Generate Media Latents"})())
        instance._references_param = cast(Any, _ConditioningInput(payloads))
        instance._duration_warning = cast(Any, type("Warning", (), {"value": "", "hide": True})())
        return instance


def _image_entry(index: int) -> ConditioningInputValue:
    return ConditioningInputValue(
        artifact=ImageUrlArtifact(value=f"image-{index}.png"),
        frame_index=index,
        strength=1.0,
        kind="image",
    )


def _video_entry(index: int) -> ConditioningInputValue:
    return ConditioningInputValue(
        artifact=VideoUrlArtifact(value=f"video-{index}.mp4"),
        frame_index=0,
        strength=1.0,
        kind="video",
    )


def _image_payload(count: int) -> MediaGenConditioningPayload:
    return MediaGenConditioningPayload(
        mode=ConditioningMode.IMAGE,
        entries=tuple(_image_entry(index) for index in range(count)),
    )


def _video_payload(index: int) -> MediaGenConditioningPayload:
    return MediaGenConditioningPayload(mode=ConditioningMode.VIDEO, entries=(_video_entry(index),))


def _audio_payload(count: int) -> MediaGenConditioningPayload:
    return MediaGenConditioningPayload(
        mode=ConditioningMode.AUDIO,
        entries=tuple(
            ConditioningInputValue(
                artifact=AudioUrlArtifact(value=f"audio-{index}.wav"),
                frame_index=0,
                strength=1.0,
                kind="audio",
            )
            for index in range(1, count + 1)
        ),
    )


def _install_duration_lookup(monkeypatch: pytest.MonkeyPatch, durations: dict[str, float]) -> None:
    from modular_diffusion_nodes_library.runtime_parameters import minimax_h3_ref2va_runtime_parameters as module

    monkeypatch.setattr(module, "get_reference_video_duration_seconds", lambda artifact: durations[artifact.value])
    monkeypatch.setattr(module, "get_reference_audio_duration_seconds", lambda artifact: durations[artifact.value])


@pytest.mark.parametrize(
    ("payloads", "durations", "error"),
    [
        ([], {}, "at least one image or video reference is required"),
        ([_image_payload(10)], {}, "10 images exceed the limit of 9"),
        (
            [_video_payload(1), _video_payload(2), _video_payload(3), _video_payload(4)],
            {},
            "4 videos exceed the limit of 3",
        ),
        ([_video_payload(1)], {"video-1.mp4": 1.5}, "Video 1 is 1.5 s"),
        ([_image_payload(1), _audio_payload(3), _audio_payload(1)], {}, "4 audio clips exceed the limit of 3"),
        (
            [_image_payload(9), _video_payload(1), _video_payload(2), _video_payload(3), _audio_payload(1)],
            {},
            "13 references (9 images, 3 videos, 1 audio clips) exceed the limit of 12 in total",
        ),
        ([_audio_payload(2)], {}, "2 audio clips have no accompanying image or video reference"),
        ([_image_payload(1), _audio_payload(1)], {"audio-1.wav": 1.5}, "Audio 1 is 1.5 s"),
    ],
)
def test_ref2va_validation_rejects_invalid_reference_sets(
    monkeypatch: pytest.MonkeyPatch,
    payloads: list[MediaGenConditioningPayload],
    durations: dict[str, float],
    error: str,
) -> None:
    _install_duration_lookup(monkeypatch, durations)
    params = _RuntimeParameters(payloads)

    errors = params.validate_in_execution_environment()

    assert errors is not None
    assert error in str(errors[0])
    assert params._duration_warning.hide


def test_ref2va_validation_sets_and_clears_duration_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    durations: dict[str, float] = {"video-1.mp4": 10.0, "video-2.mp4": 10.0}
    _install_duration_lookup(monkeypatch, durations)
    params = _RuntimeParameters([_video_payload(1), _video_payload(2)])

    assert params.validate_in_execution_environment() is None
    assert not params._duration_warning.hide
    assert "Video 2 trimmed from 10.0 s to 5.0 s" in params._duration_warning.value

    durations.update({"video-1.mp4": 5.0, "video-2.mp4": 5.0})
    assert params.validate_in_execution_environment() is None
    assert params._duration_warning.hide
    assert params._duration_warning.value == ""


def test_ref2va_validation_sets_and_clears_audio_duration_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    durations: dict[str, float] = {"audio-1.wav": 10.0, "audio-2.wav": 10.0}
    _install_duration_lookup(monkeypatch, durations)
    params = _RuntimeParameters([_image_payload(1), _audio_payload(2)])

    assert params.validate_in_execution_environment() is None
    assert not params._duration_warning.hide
    assert params._duration_warning.value == (
        "Total reference audio duration is 20.0 s, over the 15 s limit. Audio 2 trimmed from 10.0 s to 5.0 s."
    )

    durations.update({"audio-1.wav": 5.0, "audio-2.wav": 5.0})
    assert params.validate_in_execution_environment() is None
    assert params._duration_warning.hide
    assert params._duration_warning.value == ""


def test_ref2va_duration_warning_combines_video_and_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_duration_lookup(monkeypatch, {"video-1.mp4": 20.0, "audio-1.wav": 10.0, "audio-2.wav": 10.0})
    params = _RuntimeParameters([_video_payload(1), _audio_payload(2)])

    assert params.validate_in_execution_environment() is None
    assert not params._duration_warning.hide
    assert params._duration_warning.value == (
        "Total reference video duration is 20.0 s, over the 15 s limit. Video 1 trimmed from 20.0 s to 15.0 s."
        "\n\n"
        "Total reference audio duration is 20.0 s, over the 15 s limit. Audio 2 trimmed from 10.0 s to 5.0 s."
    )


def test_ref2va_audio_and_video_durations_have_separate_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_duration_lookup(monkeypatch, {"video-1.mp4": 15.0, "audio-1.wav": 15.0})
    params = _RuntimeParameters([_video_payload(1), _audio_payload(1)])

    assert params.validate_in_execution_environment() is None
    assert params._duration_warning.hide


def test_ref2va_runtime_parameters_configures_reference_surface() -> None:
    from modular_diffusion_nodes_library.runtime_parameters.minimax_h3_ref2va_runtime_parameters import (
        MiniMaxH3Ref2VAPipelineRuntimeParameters,
    )

    conditioning_config = MiniMaxH3Ref2VAPipelineRuntimeParameters.CONDITIONING_CONFIG

    assert conditioning_config is not None
    assert conditioning_config.image is not None
    image_config = cast(Any, conditioning_config.image)
    assert image_config.min_count == 1
    assert image_config.max_count == 9
    assert not image_config.expose_strength
    assert not image_config.expose_frame_index
    assert conditioning_config.video is not None
    assert conditioning_config.video.expose_retain_audio_track
    assert conditioning_config.audio is not None
    assert (conditioning_config.audio.min_count, conditioning_config.audio.max_count) == (1, 3)


def test_ref2va_driver_and_runtime_parameters_are_registered() -> None:
    pytest.importorskip("diffusers", reason="Loads real MiniMax-H3 driver classes; run `make test/exec`.")
    pipeline_name = MiniMaxH3Ref2VAPipelineParameters.pipeline_name()

    driver_class = get_driver_class(pipeline_name)
    assert driver_class is not None
    assert driver_class.__name__ == "MiniMaxH3Ref2VALatentPipelineDriver"
    assert get_runtime_params_class(pipeline_name) is MiniMaxH3Ref2VAPipelineRuntimeParameters


def test_ref2va_driver_shares_minimax_h3_latent_namespace() -> None:
    pytest.importorskip("diffusers", reason="Loads real MiniMax-H3 driver classes; run `make test/exec`.")
    driver_class = get_driver_class(MiniMaxH3Ref2VAPipelineParameters.pipeline_name())

    assert driver_class is not None
    assert driver_class.__new__(driver_class).driver_namespace == "MiniMaxH3LatentPipelineDriver"
