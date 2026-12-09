"""Patch Diffusers single-file converters where checkpoint keys need adjustment.

Component-specific converter settings support combined and component-only checkpoints, plus
upstream key fixes that are covered by tests until Diffusers handles them itself.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from typing import Any, NamedTuple


class KeyFix(NamedTuple):
    """An upstream key rename missing from Diffusers' converter."""

    old: str
    new: str
    #: A key the fix applies to; the guard test checks Diffusers' converter against it.
    example_key: str
    #: Upstream issue that makes this fix unnecessary once resolved.
    issue: str


class ComponentConverter(NamedTuple):
    """Diffusers converter setup for one component."""

    checkpoint_prefix: str
    key_fixes: tuple[KeyFix, ...] = ()
    fix_after_conversion: bool = False


class ConfigModelTypeOverride(NamedTuple):
    """Use a distinct config lookup type when a pipeline and checkpoint marker match."""

    pipeline_name: str
    key_markers: tuple[str, ...]
    model_type: str


#: Converter setup by `SINGLE_FILE_LOADABLE_CLASSES` component name.
COMPONENT_CONVERTERS: dict[str, ComponentConverter] = {
    "LTX2VideoTransformer3DModel": ComponentConverter(
        checkpoint_prefix="model.diffusion_model.",
        key_fixes=(
            KeyFix(
                old="audio_prompt_adaln_single.",
                new="audio_prompt_adaln.",
                example_key="audio_prompt_adaln_single.linear.bias",
                issue="https://github.com/huggingface/diffusers/issues/14145",
            ),
            KeyFix(
                old="prompt_adaln_single.",
                new="prompt_adaln.",
                example_key="prompt_adaln_single.linear.bias",
                issue="https://github.com/huggingface/diffusers/issues/14145",
            ),
        ),
    ),
    "AutoencoderKLLTX2Video": ComponentConverter(
        checkpoint_prefix="vae.",
        fix_after_conversion=True,
        key_fixes=(
            KeyFix(
                old="decoder.up_blocks.7.",
                new="decoder.up_blocks.3.upsamplers.0.",
                example_key="decoder.up_blocks.7.conv.weight",
                issue="https://github.com/huggingface/diffusers/issues/14145",
            ),
            KeyFix(
                old="decoder.up_blocks.8.",
                new="decoder.up_blocks.3.",
                example_key="decoder.up_blocks.8.conv.weight",
                issue="https://github.com/huggingface/diffusers/issues/14145",
            ),
        ),
    ),
    "AutoencoderKLLTX2Audio": ComponentConverter(checkpoint_prefix="audio_vae."),
}

CONFIG_MODEL_TYPE_OVERRIDES = (
    ConfigModelTypeOverride(
        pipeline_name="LTX2Pipeline",
        key_markers=("prompt_adaln_single.", "decoder.up_blocks.7.", "decoder.up_blocks.8."),
        model_type="ltx2-versioned",
    ),
)
_PATCH_LOCK = threading.RLock()


def apply_key_fixes(checkpoint: dict[str, Any], fixes: tuple[KeyFix, ...]) -> None:
    """Rename matching keys in place without overwriting already-converted weights."""
    for key in list(checkpoint):
        new_key = key
        for fix in fixes:
            new_key = new_key.replace(fix.old, fix.new)
        if new_key == key:
            continue
        if new_key in checkpoint:
            checkpoint.pop(key)
            continue
        checkpoint[new_key] = checkpoint.pop(key)


def _component_checkpoint(checkpoint: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Select one component from a combined checkpoint, or copy a component-only checkpoint."""
    component_keys = {key: value for key, value in checkpoint.items() if key.startswith(prefix)}
    if component_keys:
        return component_keys
    return dict(checkpoint)


def adjust_single_file_config_model_type(pipeline_cls: type, checkpoint: Any, model_type: str | None) -> str | None:
    """Select a config lookup type when the pipeline and checkpoint markers identify a variant."""
    if not isinstance(checkpoint, dict):
        return model_type

    for override in CONFIG_MODEL_TYPE_OVERRIDES:
        is_matching_pipeline = any(base.__name__ == override.pipeline_name for base in pipeline_cls.__mro__)
        has_matching_key = any(
            isinstance(key, str) and any(marker in key for marker in override.key_markers) for key in checkpoint
        )
        if is_matching_pipeline and has_matching_key:
            return override.model_type

    return model_type


def _wrap_component_converter(converter: Callable[..., Any], component: ComponentConverter) -> Callable[..., Any]:
    @wraps(converter)
    def convert(checkpoint: dict[str, Any], **kwargs: Any) -> Any:
        component_checkpoint = _component_checkpoint(checkpoint, component.checkpoint_prefix)
        if component.key_fixes and not component.fix_after_conversion:
            apply_key_fixes(component_checkpoint, component.key_fixes)

        converted = converter(checkpoint=component_checkpoint, **kwargs)
        if component.fix_after_conversion:
            apply_key_fixes(converted, component.key_fixes)
        return converted

    return convert


@contextmanager
def single_file_converter_fixes(loadable_name: str) -> Iterator[None]:
    """Temporarily patch registered converters while loading a single-file component."""
    if loadable_name not in COMPONENT_CONVERTERS:
        yield
        return

    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES

    with _PATCH_LOCK:
        original_converters = {
            component_name: SINGLE_FILE_LOADABLE_CLASSES[component_name]["checkpoint_mapping_fn"]
            for component_name in COMPONENT_CONVERTERS
        }
        try:
            for component_name, component in COMPONENT_CONVERTERS.items():
                entry = SINGLE_FILE_LOADABLE_CLASSES[component_name]
                entry["checkpoint_mapping_fn"] = _wrap_component_converter(
                    original_converters[component_name], component
                )
            yield
        finally:
            for component_name, converter in original_converters.items():
                SINGLE_FILE_LOADABLE_CLASSES[component_name]["checkpoint_mapping_fn"] = converter
