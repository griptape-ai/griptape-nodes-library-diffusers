"""Persist and reload post-hoc optimum.quanto packed weights.

Save uses the standard Diffusers/HF slot folder (`save_pretrained` safetensors
with `weight._data` / `weight._scale`). Load wraps the rebuilt module with
`optimum.quanto.requantize` so those keys are consumed. This is not a second
Absmax pass.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline  # type: ignore[reportMissingImports]
    from torch import nn

logger = logging.getLogger("modular_diffusers_nodes_library")

QUANT_MAP_FILENAME = "quantization_map.json"


#: int8 and fp8 weights save as `weight._data`; int4 packs its data a level deeper, as `weight._data._data`.
_PACKED_WEIGHT_SUFFIXES = ("weight._data._data", "weight._data")


def _state_has_packed_weights(keys: Iterable[str]) -> bool:
    return any(key.endswith(_PACKED_WEIGHT_SUFFIXES) for key in keys)


def component_quantization_map(component: Any) -> dict[str, dict[str, str]]:
    from torch import nn

    try:
        from optimum.quanto import quantization_map
    except ImportError:
        return {}
    if not isinstance(component, nn.Module):
        return {}
    return quantization_map(component)


def write_quantization_map(folder: Path, qmap: dict[str, dict[str, str]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / QUANT_MAP_FILENAME).write_text(json.dumps(qmap, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_quantization_map(folder: Path) -> dict[str, dict[str, str]]:
    path = folder / QUANT_MAP_FILENAME
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Attempted to read {path}. Failed because the file is not a JSON object."
        raise ValueError(msg)
    return data


def write_packed_quant_maps(pipe: DiffusionPipeline, folder: Path) -> list[str]:
    """Write a map under each component slot that actually has QModules."""
    folder = Path(folder)
    written: list[str] = []
    for name, component in _iter_components(pipe):
        qmap = component_quantization_map(component)
        if not qmap or not _state_has_packed_weights(component.state_dict()):
            continue
        write_quantization_map(folder / name, qmap)
        written.append(name)
    return sorted(written)


def _iter_components(pipe: Any) -> list[tuple[str, Any]]:
    components = getattr(pipe, "components", None)
    if isinstance(components, dict) and components:
        return [(name, component) for name, component in components.items() if component is not None]
    return []


def load_slot_state_dict(folder: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    folder = Path(folder)
    files = sorted(path for path in folder.glob("*.safetensors") if path.is_file())
    if not files:
        msg = f"Attempted to load packed weights from {folder}. Failed because no .safetensors files were found."
        raise FileNotFoundError(msg)
    state: dict[str, torch.Tensor] = {}
    for path in files:
        state.update(load_file(path))
    return state


def _align_state_dict_to_qmap(
    state: dict[str, torch.Tensor],
    qmap: dict[str, dict[str, str]],
) -> dict[str, torch.Tensor]:
    """Map checkpoint key prefixes onto in-memory module names.

    Transformers `save_pretrained` still writes CLIP-L keys under `text_model.*`
    even when the loaded module names are `encoder.*`. quanto `requantize` then
    does `load_state_dict(..., strict=False)` and silently drops the packed
    tensors, leaving QLinear layers on randomly initialized floats.
    """
    if not qmap or not state:
        return state
    packed_suffix = "weight._data"
    if any(key.endswith("weight._data._data") for key in state):
        packed_suffix = "weight._data._data"
    target_keys = {f"{name}.{packed_suffix}" for name in qmap}
    return align_state_dict_to_module_keys(state, target_keys)


def align_state_dict_to_module_keys(
    state: dict[str, torch.Tensor],
    target_keys: set[str],
) -> dict[str, torch.Tensor]:
    """Strip or keep a uniform checkpoint prefix so keys match an in-memory module."""
    if not state or not target_keys:
        return state
    if target_keys <= set(state):
        return state
    sample = next(iter(target_keys))
    prefixes = {key[: -len(sample)] for key in state if key.endswith(sample) and len(key) > len(sample)}
    if len(prefixes) == 1:
        prefix = prefixes.pop()
        aligned = {(key[len(prefix) :] if key.startswith(prefix) else key): value for key, value in state.items()}
        if target_keys <= set(aligned):
            logger.info("Stripping checkpoint key prefix %r to match module names", prefix)
            return aligned
    msg = (
        "Attempted to align a GGUF state dict to module keys. Failed because the "
        f"checkpoint keys do not match the module (sample module key {sample!r})."
    )
    raise ValueError(msg)


def _assert_qmodules_frozen(component: nn.Module, qmap: dict[str, dict[str, str]], folder: Path) -> None:
    from optimum.quanto import QModuleMixin

    frozen = sum(
        1 for module in component.modules() if isinstance(module, QModuleMixin) and hasattr(module.weight, "_data")
    )
    if frozen != len(qmap):
        msg = (
            f"Attempted to requantize {type(component).__name__} from {folder}. "
            f"Failed because {frozen} frozen QModules were restored but the map lists {len(qmap)}."
        )
        raise RuntimeError(msg)


def _cast_unpacked_floats(model: nn.Module, dtype: torch.dtype) -> None:
    from torch import nn

    for module in model.modules():
        for name, param in list(module.named_parameters(recurse=False)):
            if hasattr(param, "_data"):
                continue
            if param.dtype.is_floating_point and param.dtype != dtype:
                setattr(module, name, nn.Parameter(param.data.to(dtype)))
        for name, buf in list(module.named_buffers(recurse=False)):
            if buf.dtype.is_floating_point and buf.dtype != dtype:
                module.register_buffer(name, buf.to(dtype), persistent=True)


def requantize_component(
    component: nn.Module,
    folder: Path,
    *,
    state: dict[str, torch.Tensor] | None = None,
    unpacked_dtype: torch.dtype | None = None,
) -> None:
    import torch
    from optimum.quanto import requantize

    folder = Path(folder)
    qmap = read_quantization_map(folder)
    if not qmap:
        msg = f"Attempted to requantize {type(component).__name__} from {folder}. Failed because {QUANT_MAP_FILENAME} is missing."
        raise FileNotFoundError(msg)
    if state is None:
        state = load_slot_state_dict(folder)
    state = _align_state_dict_to_qmap(state, qmap)
    # Not a second quantisation pass: requantize restores QModules from saved weight._data + map.
    with _unpack_without_compiled_kernel():
        requantize(component, state, qmap, device=torch.device("cpu"))
    _assert_qmodules_frozen(component, qmap, folder)
    if unpacked_dtype is not None:
        _cast_unpacked_floats(component, unpacked_dtype)


@contextmanager
def _unpack_without_compiled_kernel() -> Iterator[None]:
    """Unpack quanto int4 weights with plain torch while a slot is restored.

    Restoring a saved int4 weight makes quanto unpack it, and its unpack kernel is a C++ extension compiled
    on first use, which needs ninja and a compiler. A freshly quantized weight is never unpacked, so only a
    load hits this. The unpack is the inverse of quanto's `pack_weights`.
    """
    import torch
    from optimum.quanto.tensor.packed import PackedTensor

    def unpack(self: PackedTensor) -> torch.Tensor:
        bits = self.bits
        mask = (1 << bits) - 1
        values_per_item = 8 // bits
        data = self._data  # noqa: SLF001
        unpacked = torch.cat([(data >> (bits * i)) & mask for i in range(values_per_item)], dim=0)
        return unpacked[: self.shape[0]]

    original = PackedTensor.unpack
    PackedTensor.unpack = unpack
    try:
        yield
    finally:
        PackedTensor.unpack = original


def _checkpoint_has_packed_weights(slot_dir: Path) -> bool:
    """Whether a slot's safetensors hold packed quanto tensors. Reads file headers only."""
    from safetensors import safe_open

    for path in sorted(slot_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as checkpoint:
            if _state_has_packed_weights(checkpoint.keys()):
                return True
    return False


def packed_quant_slot_names(folder: Path) -> list[str]:
    """Slots of a baked folder that have both a quantization map and packed weights to restore.

    A map beside ordinary weights is not a packed slot: it loads like any other component, and
    `apply_packed_quant_from_folder` warns about it and leaves it alone.
    """
    return sorted(
        path.parent.name
        for path in Path(folder).glob(f"*/{QUANT_MAP_FILENAME}")
        if _checkpoint_has_packed_weights(path.parent)
    )


def load_packed_quant_component(component_cls: type, slot_dir: Path, *, dtype: torch.dtype) -> nn.Module:
    """Load one packed slot on CPU and restore its quantized weights there.

    Used when the pipeline itself loads with a device map: a packed checkpoint has no plain
    `weight` for its quantized layers, so those parameters stay on `meta` and cannot be dispatched.
    """
    component = component_cls.from_pretrained(str(slot_dir), torch_dtype=dtype, local_files_only=True)
    requantize_component(component, slot_dir, unpacked_dtype=dtype)
    return component


def load_packed_quant_components(
    folder: Path,
    component_class_for: Callable[[str], type],
    *,
    dtype: torch.dtype,
    exclude: Collection[str] = (),
) -> dict[str, nn.Module]:
    """Restore every packed slot of a baked folder on CPU, keyed by slot name.

    The result is passed to a device-mapped pipeline load as ready-made components: diffusers still
    counts their size when balancing devices, but neither loads nor moves them.
    """
    folder = Path(folder)
    return {
        slot: load_packed_quant_component(component_class_for(slot), folder / slot, dtype=dtype)
        for slot in packed_quant_slot_names(folder)
        if slot not in exclude
    }


def place_on_assigned_devices(pipe: Any, components: dict[str, nn.Module]) -> None:
    """Move ready-made components to the devices the pipeline's balanced map assigned them.

    Diffusers places the components it loads itself the same way: each goes whole to one device.
    """
    assigned = getattr(pipe, "hf_device_map", None)
    if not isinstance(assigned, dict):
        return
    for slot, component in components.items():
        device = assigned.get(slot)
        if device is not None:
            component.to(device)


def apply_packed_quant_from_folder(
    pipe: Any,
    folder: Path,
    *,
    unpacked_dtype: torch.dtype | None = None,
    skip: Collection[str] = (),
) -> list[str]:
    """Requantize every slot that has a map. Mutates `pipe` components in place."""
    from torch import nn

    folder = Path(folder)
    applied: list[str] = []
    for name, component in _iter_components(pipe):
        if not isinstance(component, nn.Module) or name in skip:
            continue
        slot_dir = folder / name
        if not (slot_dir / QUANT_MAP_FILENAME).is_file():
            continue
        try:
            state = load_slot_state_dict(slot_dir)
        except FileNotFoundError:
            continue
        if not _state_has_packed_weights(state):
            logger.warning(
                "Skipping requantize for %s; %s has a map but no packed weight._data keys.",
                name,
                slot_dir,
            )
            continue
        logger.info("Reloading packed quanto weights for %s from %s", name, slot_dir)
        requantize_component(component, slot_dir, state=state, unpacked_dtype=unpacked_dtype)
        applied.append(name)
    return sorted(applied)
