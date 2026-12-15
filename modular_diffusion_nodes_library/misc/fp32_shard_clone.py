"""Keep a diffusers load on Windows from holding every checkpoint shard in memory.

A parameter in `_keep_in_fp32_modules` loaded from an fp32 checkpoint is not copied, so it stays a view into its
shard's buffer and keeps the whole shard alive. WAN 2.2 stores 54 GB of fp32 shards per transformer, so a quantized
build runs out of RAM. Cloning those few small tensors (about 110 MiB) lets each shard go.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

_INSTALLED_MARKER = "_clones_kept_fp32_tensors"


def clone_kept_fp32_tensors(state_dict: dict[str, Any], keep_in_fp32_modules: list[str] | None) -> None:
    """Replace each fp32 tensor diffusers will keep as fp32 with a copy that owns its storage.

    Other tensors are cast, which already copies them.
    """
    import torch  # type: ignore[reportMissingImports]

    if not keep_in_fp32_modules:
        return

    for name, tensor in list(state_dict.items()):
        if tensor.dtype != torch.float32:
            continue
        if not any(module in name.split(".") for module in keep_in_fp32_modules):
            continue
        state_dict[name] = tensor.clone()


@contextmanager
def fp32_shard_clone_hook() -> Iterator[None]:
    """Clone kept-fp32 tensors in diffusers' `load_model_dict_into_meta` while inside the `with`. Windows only.

    The original is restored on exit, even if the load raises. The patch is process-wide, so concurrent loads on
    threads would share it.
    """
    if sys.platform != "win32":
        yield
        return

    import diffusers.models.model_loading_utils as model_loading_utils  # type: ignore[reportMissingImports]

    original = model_loading_utils.load_model_dict_into_meta
    if getattr(original, _INSTALLED_MARKER, False):
        yield
        return

    def load_model_dict_into_meta(
        model: Any, state_dict: Any, *args: Any, keep_in_fp32_modules: list[str] | None = None, **kwargs: Any
    ) -> Any:
        clone_kept_fp32_tensors(state_dict, keep_in_fp32_modules)
        return original(model, state_dict, *args, keep_in_fp32_modules=keep_in_fp32_modules, **kwargs)

    setattr(load_model_dict_into_meta, _INSTALLED_MARKER, True)
    model_loading_utils.load_model_dict_into_meta = load_model_dict_into_meta
    try:
        yield
    finally:
        model_loading_utils.load_model_dict_into_meta = original
