from __future__ import annotations

from typing import cast

import pytest
from griptape.artifacts.audio_url_artifact import AudioUrlArtifact
from griptape_nodes.exe_types.node_types import BaseNode

from modular_diffusion_nodes_library.runtime_parameters.conditioning_runtime_parameter import (
    MediaGenConditioningRuntimeParameter,
)
from modular_diffusion_nodes_library.utils.conditioning_utils import ConditioningMode


def _runtime_parameter(
    accepted_modes: tuple[ConditioningMode, ...],
) -> MediaGenConditioningRuntimeParameter:
    return MediaGenConditioningRuntimeParameter(
        cast(BaseNode, object()),
        param_name="reference_media",
        accepted_modes=accepted_modes,
    )


def test_raw_audio_is_advertised_and_coerced_when_audio_is_accepted() -> None:
    parameter = _runtime_parameter((ConditioningMode.IMAGE, ConditioningMode.VIDEO, ConditioningMode.AUDIO))
    audio = AudioUrlArtifact(value="https://example.test/voice.wav")

    assert "AudioUrlArtifact" in parameter._get_input_types()
    payloads = parameter._coerce_to_payloads(audio)

    assert len(payloads) == 1
    assert payloads[0].mode is ConditioningMode.AUDIO
    assert len(payloads[0].entries) == 1
    entry = payloads[0].entries[0]
    assert entry.artifact is audio
    assert entry.kind == "audio"


def test_raw_audio_is_not_advertised_or_coerced_without_audio_mode() -> None:
    parameter = _runtime_parameter((ConditioningMode.IMAGE, ConditioningMode.VIDEO))
    audio = AudioUrlArtifact(value="https://example.test/voice.wav")

    assert "AudioUrlArtifact" not in parameter._get_input_types()
    with pytest.raises(ValueError, match="MediaGenConditioningPayload is required"):
        parameter._coerce_to_payloads(audio)
