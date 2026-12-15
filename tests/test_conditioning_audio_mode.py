"""Audio mode on Set Reference Media: 1 to 3 clip inputs, each taking an audio file or a video's soundtrack.

The layout is pure data, so it is checked without a node. The rewrap of a connected video into an
`AudioUrlArtifact` is checked through the coordinator with a stub node, since it only reads parameter values.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape.artifacts.video_url_artifact import VideoUrlArtifact

from modular_diffusion_nodes_library.parameters.conditioning_parameters import _default_config
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_layout import (
    PARAM_CONDITIONING_TYPE,
    PARAM_NUM_AUDIO_CLIPS,
    PARAM_VIDEO_RETAIN_AUDIO_TRACK,
    AudioConditioningConfig,
    ConditioningInput,
    FlexibleImageConfig,
    MediaGenConditioningConfig,
    VideoConditioningConfig,
)
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.parameter import (
    MediaGenConditioningParameter,
)
from modular_diffusion_nodes_library.runtime_parameters.minimax_h3_ref2va_runtime_parameters import (
    MiniMaxH3Ref2VAPipelineRuntimeParameters,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import ConditioningMode


def _audio_layout(count: Any = None):
    control_values: dict[str, Any] = {PARAM_CONDITIONING_TYPE: ConditioningMode.AUDIO.value}
    if count is not None:
        control_values[PARAM_NUM_AUDIO_CLIPS] = count
    return _default_config().derive_layout(control_values)


def test_audio_is_offered_with_no_pipeline_connected() -> None:
    toggle = _default_config().derive_layout({}).control_params[0]

    assert toggle.choices == ("image", "video", "audio")
    assert toggle.default == "image"


def test_audio_mode_starts_with_one_clip_and_a_one_to_three_slider() -> None:
    layout = _audio_layout()

    slider = layout.control_params[1]
    assert slider.name == PARAM_NUM_AUDIO_CLIPS
    assert (slider.slider_min, slider.slider_max, slider.default) == (1, 3, 1)
    assert [ci.media_param for ci in layout.cond_inputs] == ["audio_0"]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (1, ["audio_0"]),
        (3, ["audio_0", "audio_1", "audio_2"]),
        (7, ["audio_0", "audio_1", "audio_2"]),
        (0, ["audio_0"]),
    ],
)
def test_the_clip_count_follows_the_slider_within_its_range(requested: int, expected: list[str]) -> None:
    assert [ci.media_param for ci in _audio_layout(requested).cond_inputs] == expected


def test_audio_clips_have_no_strength_frame_index_or_group() -> None:
    layout = _audio_layout(2)

    assert layout.all_param_names == (PARAM_CONDITIONING_TYPE, PARAM_NUM_AUDIO_CLIPS, "audio_0", "audio_1")
    assert [ci.label for ci in layout.cond_inputs] == ["Audio 1", "Audio 2"]


def test_a_pipeline_without_audio_falls_back_from_audio_mode() -> None:
    """A saved audio selection on a pipeline that does not declare audio resolves to its first mode."""
    config = MediaGenConditioningConfig(image=FlexibleImageConfig(), video=VideoConditioningConfig())

    layout = config.derive_layout({PARAM_CONDITIONING_TYPE: ConditioningMode.AUDIO.value})

    assert ConditioningMode.AUDIO.value not in layout.control_params[0].choices
    assert all(ci.kind == "image" for ci in layout.cond_inputs)


def _ref2va_config() -> MediaGenConditioningConfig:
    config = MiniMaxH3Ref2VAPipelineRuntimeParameters.CONDITIONING_CONFIG
    assert config is not None
    return config


def test_ref2va_offers_audio_mode_with_one_to_three_clips() -> None:
    config = _ref2va_config()

    assert config.derive_layout({}).control_params[0].choices == ("image", "video", "audio")
    layout = config.derive_layout({PARAM_CONDITIONING_TYPE: ConditioningMode.AUDIO.value, PARAM_NUM_AUDIO_CLIPS: 3})
    slider = layout.control_params[1]
    assert (slider.slider_min, slider.slider_max) == (1, 3)
    assert [ci.media_param for ci in layout.cond_inputs] == ["audio_0", "audio_1", "audio_2"]


def test_ref2va_video_input_exposes_audio_track_toggle() -> None:
    layout = _ref2va_config().derive_layout({PARAM_CONDITIONING_TYPE: ConditioningMode.VIDEO.value})

    (video_input,) = layout.cond_inputs
    assert video_input.expose_retain_audio_track
    assert PARAM_VIDEO_RETAIN_AUDIO_TRACK in layout.all_param_names


def test_other_pipeline_video_input_has_no_audio_track_toggle() -> None:
    layout = _default_config().derive_layout({PARAM_CONDITIONING_TYPE: ConditioningMode.VIDEO.value})

    (video_input,) = layout.cond_inputs
    assert not video_input.expose_retain_audio_track
    assert PARAM_VIDEO_RETAIN_AUDIO_TRACK not in layout.all_param_names


def test_an_audio_config_needs_at_least_one_clip() -> None:
    with pytest.raises(ValueError, match="min_count must be >= 1"):
        AudioConditioningConfig(min_count=0)


class _StubNode:
    name = "Set Reference Media"

    def __init__(self, values: dict[str, Any]) -> None:
        self._values = values

    def get_parameter_value(self, name: str) -> Any:
        return self._values.get(name)


def _resolve_video(retain_audio_track: bool | None):
    values: dict[str, Any] = {"video": VideoUrlArtifact(value="https://example.test/clip.mp4")}
    if retain_audio_track is not None:
        values[PARAM_VIDEO_RETAIN_AUDIO_TRACK] = retain_audio_track
    conditioning_input = (
        _ref2va_config().derive_layout({PARAM_CONDITIONING_TYPE: ConditioningMode.VIDEO.value}).cond_inputs[0]
    )
    parameter = MediaGenConditioningParameter(cast(Any, _StubNode(values)), _ref2va_config())
    return parameter._value_for_input(conditioning_input)  # noqa: SLF001 - the unit under test


def test_ref2va_video_payload_carries_the_audio_track_choice() -> None:
    assert _resolve_video(True).retain_audio_track
    assert not _resolve_video(False).retain_audio_track


def test_ref2va_video_payload_defaults_to_stripping_for_old_workflows() -> None:
    assert not _resolve_video(None).retain_audio_track


def _resolve(artifact: Any):
    parameter = MediaGenConditioningParameter(cast(Any, _StubNode({"audio_0": artifact})), _default_config())
    return parameter._value_for_input(ConditioningInput.audio(0))  # noqa: SLF001 - the unit under test


def test_a_connected_video_contributes_its_soundtrack_as_an_audio_artifact() -> None:
    value = _resolve(VideoUrlArtifact(value="http://localhost:8124/static/clip.mp4"))

    assert value.kind == "audio"
    assert type(value.artifact) is AudioUrlArtifact
    assert value.artifact.value == "http://localhost:8124/static/clip.mp4"


def test_a_connected_audio_file_passes_through_unchanged() -> None:
    audio = AudioUrlArtifact(value="http://localhost:8124/static/voice.wav")

    assert _resolve(audio).artifact is audio
