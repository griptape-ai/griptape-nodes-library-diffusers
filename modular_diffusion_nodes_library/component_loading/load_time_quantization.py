"""Quantization with torchao, chosen by the Build Pipeline's `quantization_mode`.

Every mode is torchao weight-only quantization, so a quantized component is an ordinary diffusers or transformers
component that carries a torchao `quantization_config`. Its `save_pretrained` writes safetensors and its
`from_pretrained` reads them back, so a Full Pipeline save needs no code of its own for quantized weights.

- `load_time_quantization_config` is the config handed to `from_pretrained`, which quantizes each parameter as it
  streams in: the peak is the quantized size.
- `quantize_loaded_component` quantizes a component that is already loaded, for the slots a pipeline type does not
  quantize at load. It attaches the quantizer a load would have, which is what lets that component save.

Only `nn.Linear` weights are quantized, so convolution-heavy components (the VAEs, the vocoder) keep their weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class Int4ScaleSearch(StrEnum):
    """How int4 picks each group's scale. Values match torchao's `Int4ChooseQParamsAlgorithm` member names."""

    #: torchao's default. It clamps each scale to at least bf16 eps, which wrecks models with very small weights,
    #: like FLUX.2 [dev].
    TINYGEMM = "TINYGEMM"
    #: The same min/max scale with a far smaller clamp, and a fitted zero point, so small weights stay accurate.
    HQQ = "HQQ"


@dataclass(frozen=True)
class QuantizationOptions:
    """Per-pipeline tuning of `quantization_mode`. A pipeline overrides only the fields it needs."""

    int4_scale_search: Int4ScaleSearch = Int4ScaleSearch.TINYGEMM


#: Each mode was checked to load, run, save, and load again.
LOAD_TIME_QUANTIZATION_MODES = frozenset({"fp8", "int8", "int4"})

#: Modules left unquantized, matched on the last part of their name.
_EXCLUDED_MODULES = ["proj_out", "lm_head"]

#: int4 weights are quantized in groups, so a layer whose input width is not a multiple of this stays as it is.
_INT4_GROUP_SIZE = 128

#: The tinygemm int4 kernel needs tensor cores, which arrive with compute capability 8.0 (Ampere).
_INT4_MIN_COMPUTE_CAPABILITY = (8, 0)


def _is_transformers_class(component_cls: type) -> bool:
    # Walk the bases: a trust_remote_code class lives in `transformers_modules.*` but still subclasses one.
    return any(base.__module__.split(".")[0] == "transformers" for base in component_cls.__mro__)


def torchao_quant_type(quantization_mode: str, options: QuantizationOptions | None = None) -> Any:
    """The torchao config that applies `quantization_mode` to a module's weights, tuned by `options`."""
    if quantization_mode not in LOAD_TIME_QUANTIZATION_MODES:
        msg = (
            f"Attempted to build a torchao quantization type. Failed with quantization_mode='{quantization_mode}' "
            f"because it is not one of {sorted(LOAD_TIME_QUANTIZATION_MODES)}."
        )
        raise ValueError(msg)

    from torchao.quantization import (  # type: ignore[reportMissingImports]
        Float8WeightOnlyConfig,
        Int4WeightOnlyConfig,
        Int8WeightOnlyConfig,
    )
    from torchao.quantization.quantize_.workflows import (  # type: ignore[reportMissingImports]
        Int4ChooseQParamsAlgorithm,
        Int4PackingFormat,
    )

    options = options or QuantizationOptions()

    if quantization_mode == "int8":
        # `version=2` is the tensor type torchao can write as safetensors; version 1 cannot.
        quant_type = Int8WeightOnlyConfig(version=2)
    elif quantization_mode == "fp8":
        quant_type = Float8WeightOnlyConfig()
    else:
        quant_type = Int4WeightOnlyConfig(
            group_size=_INT4_GROUP_SIZE,
            int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D,
            int4_choose_qparams_algorithm=Int4ChooseQParamsAlgorithm[options.int4_scale_search.value],
        )
    return quant_type


def load_time_device_map(quantization_mode: str) -> str | None:
    """The `device_map` a load must pass for `quantization_mode`, or None when it quantizes on the CPU.

    int4 packs its weights with a kernel that only exists on CUDA, so its weights must reach the GPU before they
    are quantized. A device string such as "cuda" is not a pipeline device map: `.to()` and CPU offload still work.
    """
    if quantization_mode != "int4":
        return None

    import torch  # type: ignore[reportMissingImports]

    if not torch.cuda.is_available():
        msg = (
            f"Attempted to apply quantization_mode='{quantization_mode}'. Failed because int4 quantization runs on "
            "a CUDA GPU and none is available. Try int8 or fp8, which also run without one."
        )
        raise RuntimeError(msg)

    capability = torch.cuda.get_device_capability()
    if capability < _INT4_MIN_COMPUTE_CAPABILITY:
        msg = (
            f"Attempted to apply quantization_mode='{quantization_mode}'. Failed because the GPU "
            f"'{torch.cuda.get_device_name()}' has compute capability {capability[0]}.{capability[1]} and torchao's "
            "int4 kernel needs 8.0 or newer (Ampere or later). Try int8 instead, or load a pre-quantized .gguf file "
            "for a component with a Load Component node."
        )
        raise RuntimeError(msg)
    return "cuda"


def load_time_quantization_config(
    quantization_mode: str, component_cls: type, options: QuantizationOptions | None = None
) -> Any:
    """The `quantization_config` that applies `quantization_mode` to a `component_cls` as it loads.

    A transformers model and a diffusers model take the same torchao config from different libraries.
    """
    quant_type = torchao_quant_type(quantization_mode, options)

    if _is_transformers_class(component_cls):
        from transformers import TorchAoConfig  # type: ignore[reportMissingImports]

        return TorchAoConfig(quant_type=quant_type, modules_to_not_convert=_EXCLUDED_MODULES)

    from diffusers import TorchAoConfig as DiffusersTorchAoConfig  # type: ignore[reportMissingImports]

    return DiffusersTorchAoConfig(quant_type, modules_to_not_convert=_EXCLUDED_MODULES)


def load_time_quantization_kwargs(
    quantization_mode: str, component_cls: type, options: QuantizationOptions | None = None
) -> dict[str, Any]:
    """`from_pretrained` / `from_single_file` kwargs that quantize one `component_cls` as it loads."""
    kwargs: dict[str, Any] = {
        "quantization_config": load_time_quantization_config(quantization_mode, component_cls, options)
    }
    device_map = load_time_device_map(quantization_mode)
    if device_map is not None:
        kwargs["device_map"] = device_map
    return kwargs


def _is_already_quantized(component: Any) -> bool:
    return any(type(parameter).__module__.startswith("torchao") for parameter in component.parameters())


def quantize_loaded_component(
    component: Any, quantization_mode: str, options: QuantizationOptions | None = None
) -> None:
    """Quantize `component`'s weights in place, and attach the quantizer a load-time quantization would have.

    The attached quantizer and the `quantization_config` in the component's config are what make `save_pretrained`
    write the quantized weights and `from_pretrained` read them back. A component that is already quantized is left
    as it is. Layers torchao cannot quantize (an int4 layer whose width does not fit the group size) are skipped by
    torchao itself, which is also what a load-time quantization does.
    """
    import torch  # type: ignore[reportMissingImports]
    from torchao.quantization import quantize_  # type: ignore[reportMissingImports]

    if _is_already_quantized(component):
        return

    quant_type = torchao_quant_type(quantization_mode, options)
    device_map = load_time_device_map(quantization_mode)
    for module_name, module in list(component.named_modules()):
        if not isinstance(module, torch.nn.Linear) or module_name.split(".")[-1] in _EXCLUDED_MODULES:
            continue
        # One layer at a time, so the GPU holds a single layer's full-size weights rather than the whole component's.
        original_device = module.weight.device
        quantize_(module, quant_type, filter_fn=lambda _module, _name: True, device=device_map)
        if device_map is not None:
            module.to(original_device)

    # A component with no linear layers (a VAE, a vocoder) is unchanged, and has nothing for a quantizer to read back.
    if not any(type(parameter).__module__.startswith("torchao") for parameter in component.parameters()):
        return

    config = load_time_quantization_config(quantization_mode, type(component), options)
    if _is_transformers_class(type(component)):
        from transformers.quantizers.auto import AutoHfQuantizer  # type: ignore[reportMissingImports]

        component.config.quantization_config = config
        component.hf_quantizer = AutoHfQuantizer.from_config(config, pre_quantized=True)
    else:
        from diffusers.quantizers import DiffusersAutoQuantizer  # type: ignore[reportMissingImports]

        quantizer = DiffusersAutoQuantizer.from_config(config, pre_quantized=True)
        # A load sets this while it prepares the model, and `is_serializable` reads it.
        quantizer.offload = False
        component.register_to_config(quantization_config=config.to_dict())
        component.hf_quantizer = quantizer
