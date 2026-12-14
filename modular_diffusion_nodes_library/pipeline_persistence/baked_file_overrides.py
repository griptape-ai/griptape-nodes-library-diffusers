"""Copy GGUF (and similar file) overrides into a baked folder, and restore them on load."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modular_diffusion_nodes_library.component_loading.component_slots import component_config_filename
from modular_diffusion_nodes_library.component_loading.config_resolver import HF_REPO_ID_PATTERN
from modular_diffusion_nodes_library.pipeline_persistence.recipe_codec import resolve_recipe_value

if TYPE_CHECKING:
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import ModelComponentArtifact
    from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import DiffusionPipelineArtifact

type PipeComponent = Any


def gguf_overrides_from_artifact(artifact: DiffusionPipelineArtifact) -> dict[str, ModelComponentArtifact]:
    """Slot → component artifact for overrides whose weights are a .gguf file."""
    from modular_diffusion_nodes_library.artifact_utils.component_artifact import ModelComponentArtifact

    overrides = artifact.build_data.get("_component_overrides") or {}
    if not isinstance(overrides, dict):
        return {}
    return {
        str(slot): override
        for slot, override in overrides.items()
        if isinstance(override, ModelComponentArtifact) and override.is_quantized
    }


def component_refuses_official_save(component: PipeComponent) -> bool:
    """True when hf_quantizer says the weights cannot use official save_pretrained.

    Diffusers exposes ``is_serializable`` as a property (GGUFQuantizer).
    Transformers exposes it as a method (QuantoHfQuantizer).
    """
    quantizer = getattr(component, "hf_quantizer", None)
    if quantizer is None:
        return False
    value = getattr(quantizer, "is_serializable", None)
    if callable(value):
        value = value()
    return value is False


def _quantizer_type_name(component: PipeComponent) -> str:
    quantizer = getattr(component, "hf_quantizer", None)
    if quantizer is None:
        return ""
    return type(quantizer).__name__.lower()


def is_gguf_quantizer_component(component: PipeComponent) -> bool:
    return "gguf" in _quantizer_type_name(component)


def is_torchao_quantizer_component(component: PipeComponent) -> bool:
    return "torchao" in _quantizer_type_name(component)


def iter_pipe_components(pipe: DiffusionPipeline) -> list[tuple[str, PipeComponent]]:
    components = getattr(pipe, "components", None)
    if isinstance(components, dict) and components:
        return [(name, component) for name, component in components.items() if component is not None]
    return []


def find_gguf_slots(pipe: DiffusionPipeline, artifact: DiffusionPipelineArtifact) -> set[str]:
    """Slot names that hold GGUF weights: recorded GGUF file overrides plus GGUF-quantised built components."""
    names = set(gguf_overrides_from_artifact(artifact))
    for name, component in iter_pipe_components(pipe):
        if is_gguf_quantizer_component(component):
            names.add(name)
    return names


def assert_baked_save_feasible(
    pipe: DiffusionPipeline, artifact: DiffusionPipelineArtifact, skip_slots: set[str]
) -> None:
    """Raise if a built slot cannot use official save_pretrained or a GGUF file copy."""
    gguf = gguf_overrides_from_artifact(artifact)
    for name, component in iter_pipe_components(pipe):
        if name in gguf or is_gguf_quantizer_component(component):
            if name not in skip_slots:
                msg = (
                    f"Attempted to save Full Pipeline. Failed with slot '{name}' because of an internal error: "
                    "the slot holds GGUF weights but was not excluded from save_pretrained. "
                    "Try setting Save Mode to Config Only."
                )
                raise ValueError(msg)
            if name not in gguf:
                msg = (
                    f"Attempted to save Full Pipeline. Failed with slot '{name}' because of an internal error: "
                    "the slot holds GGUF weights but no source .gguf file was recorded to copy. "
                    "Try setting Save Mode to Config Only."
                )
                raise ValueError(msg)
            continue
        if is_torchao_quantizer_component(component):
            quantizer_name = type(component.hf_quantizer).__name__
            msg = (
                f"Attempted to save Full Pipeline. Failed with slot '{name}' because it is quantised with "
                f"{quantizer_name} (torchao), which Full Pipeline save does not support. "
                "Try setting Save Mode to Config Only, or load that component unquantised or as a GGUF file."
            )
            raise ValueError(msg)
        if component_refuses_official_save(component):
            quantizer_name = type(component.hf_quantizer).__name__
            msg = (
                f"Attempted to save Full Pipeline. Failed with slot '{name}' because it is quantised with "
                f"{quantizer_name}, whose weights cannot be written to a baked folder. "
                "Try setting Save Mode to Config Only, or load that component unquantised or as a GGUF file."
            )
            raise ValueError(msg)


def quantization_method(component: PipeComponent) -> Any:
    """The quantization backend of `component` ("quanto", "bitsandbytes", ...), or None if it has no quantizer."""
    quantizer = getattr(component, "hf_quantizer", None)
    method = getattr(getattr(quantizer, "quantization_config", None), "quant_method", None)
    return getattr(method, "value", method)


def _strip_quantization_config(slot_dir: Path, slot: str) -> None:
    """Remove `quantization_config` from a saved component's config file."""
    config_path = slot_dir / component_config_filename(slot)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.pop("quantization_config", None)
    config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@contextmanager
def quanto_saved_as_post_hoc(pipe: DiffusionPipeline, folder: Path) -> Iterator[None]:
    """Save components quantized with quanto at load time the way post-hoc quantized ones are saved.

    With the quantizer set aside they write packed quanto weights, which `write_packed_quant_maps` and
    `apply_packed_quant_from_folder` restore. `quantization_config` is removed from their saved config on exit,
    so loading the folder doesn't quantize them again. The quantizers are then put back.
    """
    detached: list[tuple[str, PipeComponent, Any]] = []
    try:
        for name, component in iter_pipe_components(pipe):
            if quantization_method(component) != "quanto":
                continue
            quantizer = component.hf_quantizer
            component.hf_quantizer = None
            detached.append((name, component, quantizer))
        yield
        for name, _, _ in detached:
            _strip_quantization_config(folder / name, name)
    finally:
        for _, component, quantizer in detached:
            component.hf_quantizer = quantizer


def _noop_save_pretrained(*args: Any, **kwargs: Any) -> None:
    return None


@contextmanager
def noop_official_saves(pipe: DiffusionPipeline, slot_names: set[str]) -> Iterator[None]:
    """Replace each skipped slot's save_pretrained with a no-op, then restore."""
    restored: list[tuple[PipeComponent, Any]] = []
    for name, component in iter_pipe_components(pipe):
        if name not in slot_names or not hasattr(component, "save_pretrained"):
            continue
        original = component.save_pretrained
        component.save_pretrained = _noop_save_pretrained
        restored.append((component, original))
    try:
        yield
    finally:
        for component, original in restored:
            component.save_pretrained = original


def copy_gguf_override(override: ModelComponentArtifact, slot_dir: Path, baked_root: Path) -> dict[str, Any]:
    """Copy the .gguf (and its config) into `slot_dir`. Return a recipe dict."""
    raw_path = override.file_path
    if not raw_path:
        msg = f"Attempted to copy a GGUF override for '{override.component}'. Failed because file_path is missing."
        raise ValueError(msg)
    src = Path(raw_path)
    if not src.is_file():
        msg = f"Attempted to copy a GGUF override for '{override.component}'. Failed because '{src}' is not a file."
        raise ValueError(msg)

    slot_dir = Path(slot_dir)
    baked_root = Path(baked_root)
    slot_dir.mkdir(parents=True, exist_ok=True)
    dest = slot_dir / src.name
    shutil.copy2(src, dest)

    copied_config = _copy_override_config(override, slot_dir)
    recipe = override.to_recipe_dict()
    recipe["file_path"] = dest.relative_to(baked_root).as_posix()
    if copied_config is not None:
        recipe["config_source"] = copied_config.relative_to(baked_root).as_posix()
    return recipe


def _copy_override_config(override: ModelComponentArtifact, slot_dir: Path) -> Path | None:
    config_name = component_config_filename(override.component)
    config_source = override.config_source
    # An explicit config source is copied. Without one, the loader resolves the canonical
    # HF-cache config for the checkpoint's model type.
    if config_source:
        cfg = Path(config_source)
        if cfg.is_file():
            return _copy_config_file(cfg, slot_dir)
        if cfg.is_dir():
            config_file = cfg / config_name
            if not config_file.is_file():
                msg = (
                    f"Attempted to copy config for '{override.component}'. "
                    f"Failed because explicit config directory '{cfg}' does not contain '{config_name}'."
                )
                raise FileNotFoundError(msg)
            return _copy_config_file(config_file, slot_dir)
        if HF_REPO_ID_PATTERN.fullmatch(config_source):
            # Preserve an explicit HF repo ID; do not replace it with a sibling config file.
            return None
        msg = (
            f"Attempted to copy config for '{override.component}'. "
            f"Failed because explicit config source '{config_source}' does not exist."
        )
        raise FileNotFoundError(msg)

    return None


def _copy_config_file(config_file: Path, slot_dir: Path) -> Path:
    dest = slot_dir / config_file.name
    shutil.copy2(config_file, dest)
    return dest


def resolve_file_overrides(file_overrides: dict[str, Any], baked_path: Path) -> dict[str, ModelComponentArtifact]:
    """Rebuild component artifacts and resolve relative paths against the bake folder.

    ``file_overrides`` is the ``file_overrides`` section from ``baked-config.yaml``
    """
    from modular_diffusion_nodes_library.artifact_utils import (  # noqa: F401
        text_encoder_component_artifact as _text_encoder_component_artifact,
    )
    from modular_diffusion_nodes_library.artifact_utils import (  # noqa: F401
        tokenizer_component_artifact as _tokenizer_component_artifact,
    )
    from modular_diffusion_nodes_library.artifact_utils.component_artifact import ModelComponentArtifact

    baked_path = Path(baked_path)
    resolved: dict[str, ModelComponentArtifact] = {}
    for slot, value in file_overrides.items():
        artifact = resolve_recipe_value(value)
        if not isinstance(artifact, ModelComponentArtifact):
            msg = (
                f"Attempted to resolve file override for '{slot}'. "
                f"Failed because it is {type(artifact).__name__}, not a model component."
            )
            raise TypeError(msg)
        resolved[str(slot)] = _resolve_override_paths(artifact, baked_path)
    return resolved


def _resolve_override_paths(artifact: ModelComponentArtifact, baked_path: Path) -> ModelComponentArtifact:
    updates: dict[str, str] = {}
    file_path = artifact.file_path
    if isinstance(file_path, str) and file_path and not Path(file_path).is_absolute():
        updates["file_path"] = str((baked_path / file_path).resolve())
    config_source = artifact.config_source
    if isinstance(config_source, str) and config_source and not Path(config_source).is_absolute():
        candidate = baked_path / config_source
        if candidate.exists():
            updates["config_source"] = str(candidate.resolve())
    if not updates:
        return artifact
    return replace(artifact, **updates)
