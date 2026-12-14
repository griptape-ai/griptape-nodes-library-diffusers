"""Quantization applied while a component loads, chosen by the Build Pipeline's `quantization_mode`.

Each component is quantized in turn as it is built, so the pipeline's full-size weights are never all held at
once. A transformers model (a text encoder) and a diffusers model take the same backend's config from different
libraries, so the config is picked by the library the component's class belongs to.

- `int4` uses bitsandbytes nf4, which quantizes as the weights stream in: the peak is the quantized size.
  Where bitsandbytes is not installed (Intel Macs), `int4` uses quanto instead.
- `int8` and `fp8` use quanto, which builds the component at full size before it shrinks, so the peak is that
  one component's full size.

bitsandbytes 8-bit is not offered for `int8`: its weights do not move back to the CPU, so model offload fails.
A Full Pipeline save writes quanto components the way the post-hoc path does; see `quanto_saved_as_post_hoc`.
"""

from __future__ import annotations

from importlib.util import find_spec
from typing import Any

#: Each mode was checked to load, run, and move to the CPU and back, which is what model offload does.
LOAD_TIME_QUANTIZATION_MODES = frozenset({"fp8", "int8", "int4"})

#: quanto's name for each mode's weight type.
_QUANTO_WEIGHTS = {"fp8": "float8", "int8": "int8", "int4": "int4"}


def _is_transformers_class(component_cls: type) -> bool:
    # Walk the bases: a trust_remote_code class lives in `transformers_modules.*` but still subclasses one.
    return any(base.__module__.split(".")[0] == "transformers" for base in component_cls.__mro__)


def load_time_quantization_config(quantization_mode: str, component_cls: type) -> Any:
    """The `quantization_config` that applies `quantization_mode` to a `component_cls` as it loads."""
    if quantization_mode not in LOAD_TIME_QUANTIZATION_MODES:
        msg = (
            f"Attempted to build a load-time quantization config. Failed with quantization_mode='{quantization_mode}' "
            f"component_cls='{component_cls.__name__}' because it is not one of {sorted(LOAD_TIME_QUANTIZATION_MODES)}."
        )
        raise ValueError(msg)

    if quantization_mode == "int4" and find_spec("bitsandbytes") is not None:
        if _is_transformers_class(component_cls):
            from transformers import BitsAndBytesConfig  # type: ignore[reportMissingImports]
        else:
            from diffusers import BitsAndBytesConfig  # type: ignore[reportMissingImports]
        return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype="bfloat16")

    weights = _QUANTO_WEIGHTS[quantization_mode]
    if _is_transformers_class(component_cls):
        from transformers import QuantoConfig  # type: ignore[reportMissingImports]

        return QuantoConfig(weights=weights)

    from diffusers import QuantoConfig as DiffusersQuantoConfig  # type: ignore[reportMissingImports]

    return DiffusersQuantoConfig(weights_dtype=weights)
