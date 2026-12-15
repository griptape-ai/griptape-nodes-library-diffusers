from typing import Any
from unittest.mock import MagicMock

from modular_diffusion_nodes_library.parameters.media_gen_conditioning.conditioning_layout import (
    EMPTY_LAYOUT,
    PARAM_RETAIN_AUDIO_TRACK,
    ConditioningInput,
    Layout,
)
from modular_diffusion_nodes_library.parameters.media_gen_conditioning.node_layout_composer import LayoutComposer


class _StubNode:
    name = "Set Reference Media"

    def __init__(self, parameter_names: set[str]) -> None:
        self.parameters = {name: MagicMock() for name in parameter_names}
        for parameter in self.parameters.values():
            parameter.user_defined = False
        self.parameter_values: dict[str, Any] = {}
        self.root_ui_element = MagicMock()
        self.root_ui_element._children = []
        self.removed: list[str] = []

    def get_parameter_by_name(self, name: str) -> Any:
        return self.parameters.get(name)

    def add_parameter(self, parameter: Any) -> None:
        self.parameters[parameter.name] = parameter

    def remove_parameter_element_by_name(self, name: str) -> None:
        self.removed.append(name)
        self.parameters.pop(name, None)


def _video_input(*, expose_retain_audio_track: bool) -> ConditioningInput:
    return ConditioningInput(
        index=0,
        kind="video",
        label="Video",
        group_label="Video",
        fixed_position=None,
        expose_strength=False,
        expose_frame_index=False,
        default_strength=1.0,
        image_tooltip="Conditioning video.",
        strength_tooltip="",
        frame_index_tooltip="",
        expose_retain_audio_track=expose_retain_audio_track,
    )


def test_layout_removes_retain_audio_toggle_when_pipeline_config_hides_it() -> None:
    node = _StubNode({PARAM_RETAIN_AUDIO_TRACK, "video"})
    composer = LayoutComposer(node)  # type: ignore[arg-type]
    composer.set_current(Layout(control_params=(), cond_inputs=(_video_input(expose_retain_audio_track=True),)))

    composer.arrange(Layout(control_params=(), cond_inputs=(_video_input(expose_retain_audio_track=False),)))

    assert node.removed.count(PARAM_RETAIN_AUDIO_TRACK) == 1


def test_layout_removes_restored_retain_audio_toggle_when_config_starts_empty() -> None:
    node = _StubNode({PARAM_RETAIN_AUDIO_TRACK, "video"})
    composer = LayoutComposer(node)  # type: ignore[arg-type]
    composer.set_current(EMPTY_LAYOUT)

    composer.arrange(Layout(control_params=(), cond_inputs=(_video_input(expose_retain_audio_track=False),)))

    assert PARAM_RETAIN_AUDIO_TRACK in node.removed
