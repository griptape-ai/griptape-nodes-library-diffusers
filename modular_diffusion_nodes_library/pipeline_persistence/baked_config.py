"""Helpers that write and read the pipeline fields of a Full Pipeline save's baked-config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modular_diffusion_nodes_library.pipeline_persistence.recipe_codec import (
    require,
    require_runtime_loras,
)
from modular_diffusion_nodes_library.utils.lora_apply_utils import lora_adapter_name
from modular_diffusion_nodes_library.utils.lora_spec import LoraSpec

_BAKED_RUNTIME_METADATA_KEYS = frozenset({"is_distilled"})


def optimization_kwargs_for_baked(data: dict[str, Any]) -> dict[str, Any]:
    """Never re-apply UI quant on load when the folder already holds packed tensors."""
    kwargs = dict(data.get("optimization") or {})
    if data.get("baked_quantization_mode") or data.get("packed_quant_slots"):
        kwargs["quantization_mode"] = "None"
    return kwargs


def baked_runtime_metadata_for_save(build_data: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "is_distilled" in build_data:
        metadata["is_distilled"] = require(
            build_data["is_distilled"],
            bool,
            "Pipeline is_distilled runtime metadata",
        )
    return metadata


def baked_runtime_metadata_for_load(data: dict[str, Any]) -> dict[str, Any]:
    metadata = require(data.get("runtime_metadata", {}), dict, "Baked pipeline runtime metadata")
    unsupported_keys = set(metadata) - _BAKED_RUNTIME_METADATA_KEYS
    if unsupported_keys:
        names = ", ".join(sorted(str(key) for key in unsupported_keys))
        msg = f"Baked pipeline contains unsupported runtime metadata: {names}"
        raise ValueError(msg)

    if "is_distilled" not in metadata:
        return {}
    return {
        "is_distilled": require(
            metadata["is_distilled"],
            bool,
            "Baked pipeline is_distilled runtime metadata",
        )
    }


def baked_file_override_build_data(data: dict[str, Any], baked_path: Path) -> dict[str, Any]:
    file_overrides = data.get("file_overrides") or {}
    if not isinstance(file_overrides, dict) or not file_overrides:
        return {}
    from modular_diffusion_nodes_library.pipeline_persistence.baked_file_overrides import resolve_file_overrides

    return {"_component_overrides": resolve_file_overrides(file_overrides, baked_path)}


def _resolve_baked_runtime_lora_path(raw_path: str, baked_root: Path) -> Path:
    relative_path = Path(raw_path)
    if relative_path.is_absolute():
        msg = f"Baked runtime LoRA path must be relative to the baked folder: {raw_path}"
        raise ValueError(msg)

    resolved_path = (baked_root / relative_path).resolve()
    if not resolved_path.is_relative_to(baked_root):
        msg = f"Baked runtime LoRA path escapes the baked folder: {raw_path}"
        raise ValueError(msg)

    if not resolved_path.is_file():
        adapter_name = lora_adapter_name(str(resolved_path))
        msg = (
            f"Runtime LoRA adapter '{adapter_name}' cannot be loaded because "
            f"'{relative_path.as_posix()}' is missing from baked pipeline '{baked_root}'."
        )
        raise FileNotFoundError(msg)
    return resolved_path


def baked_runtime_loras(data: dict[str, Any], baked_path: Path) -> dict[str, LoraSpec]:
    entries = require_runtime_loras(data.get("runtime_loras", []))
    baked_root = baked_path.resolve()
    specs: dict[str, LoraSpec] = {}
    for entry in entries:
        resolved_path = _resolve_baked_runtime_lora_path(entry["path"], baked_root)
        path = str(resolved_path)
        if path in specs:
            msg = f"Baked pipeline contains duplicate runtime LoRA path: {entry['path']}"
            raise ValueError(msg)
        specs[path] = LoraSpec(path=path, weight=float(entry["weight"]))
    return specs
