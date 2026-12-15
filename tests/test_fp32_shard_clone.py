"""The fp32 shard clone hook frees shards held by kept-fp32 tensors, and still wraps what diffusers calls.

A diffusers upgrade that renames the wrapped function would silently turn the hook off, so these tests pin it.
"""

from __future__ import annotations

import inspect
import sys

import pytest

from modular_diffusion_nodes_library.misc.fp32_shard_clone import clone_kept_fp32_tensors, fp32_shard_clone_hook


def test_only_kept_fp32_tensors_are_copied() -> None:
    torch = pytest.importorskip("torch", reason="Needs real tensors; run `make test/exec`.")
    shard = torch.zeros(64, dtype=torch.float32)
    weight = shard[:16]
    kept = shard[16:24]
    kept_bf16 = torch.zeros(8, dtype=torch.bfloat16)
    state_dict = {
        "blocks.0.attn1.to_q.weight": weight,
        "blocks.0.norm2.weight": kept,
        "blocks.0.norm3.weight": kept_bf16,
    }

    clone_kept_fp32_tensors(state_dict, ["norm1", "norm2", "norm3"])

    assert state_dict["blocks.0.norm2.weight"].untyped_storage().data_ptr() != shard.untyped_storage().data_ptr()
    assert torch.equal(state_dict["blocks.0.norm2.weight"], kept)
    # The big weights keep sharing the shard, so nothing is copied that does not have to be.
    assert state_dict["blocks.0.attn1.to_q.weight"] is weight
    assert state_dict["blocks.0.norm3.weight"] is kept_bf16


def test_the_wrapped_diffusers_function_is_the_one_a_shard_load_calls() -> None:
    pytest.importorskip("diffusers", reason="Reads the real diffusers loader; run `make test/exec`.")
    import diffusers.models.model_loading_utils as model_loading_utils  # type: ignore[reportMissingImports]

    parameters = inspect.signature(model_loading_utils.load_model_dict_into_meta).parameters

    assert {"state_dict", "keep_in_fp32_modules"} <= set(parameters)
    # `_load_shard_file` looks the function up in its module's globals, which is what the hook replaces.
    assert "load_model_dict_into_meta" in model_loading_utils._load_shard_file.__code__.co_names  # noqa: SLF001


@pytest.mark.parametrize(("platform", "wrapped"), [("win32", True), ("linux", False)])
def test_hook_wraps_once_inside_the_context_and_only_on_windows(
    monkeypatch: pytest.MonkeyPatch, platform: str, wrapped: bool
) -> None:
    pytest.importorskip("diffusers", reason="Patches the real diffusers loader; run `make test/exec`.")
    import diffusers.models.model_loading_utils as model_loading_utils  # type: ignore[reportMissingImports]

    original = model_loading_utils.load_model_dict_into_meta
    monkeypatch.setattr(model_loading_utils, "load_model_dict_into_meta", original)
    monkeypatch.setattr(sys, "platform", platform)

    with fp32_shard_clone_hook():
        inside = model_loading_utils.load_model_dict_into_meta
        with fp32_shard_clone_hook():
            assert model_loading_utils.load_model_dict_into_meta is inside

    assert (inside is not original) == wrapped
    assert model_loading_utils.load_model_dict_into_meta is original


def test_original_is_restored_when_the_load_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("diffusers", reason="Patches the real diffusers loader; run `make test/exec`.")
    import diffusers.models.model_loading_utils as model_loading_utils  # type: ignore[reportMissingImports]

    original = model_loading_utils.load_model_dict_into_meta
    monkeypatch.setattr(model_loading_utils, "load_model_dict_into_meta", original)
    monkeypatch.setattr(sys, "platform", "win32")

    with pytest.raises(MemoryError), fp32_shard_clone_hook():
        raise MemoryError

    assert model_loading_utils.load_model_dict_into_meta is original
