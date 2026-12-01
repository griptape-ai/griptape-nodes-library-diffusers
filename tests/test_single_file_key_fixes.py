from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest

from modular_diffusion_nodes_library.misc.single_file_key_fixes import (
    COMPONENT_CONVERTERS,
    KeyFix,
    apply_key_fixes,
)


def test_apply_key_fixes_renames_matching_keys_only() -> None:
    fixes = (KeyFix(old="a_old.", new="a_new.", example_key="a_old.x", issue=""),)
    checkpoint = {"a_old.w": 1, "prefix_a_old.w": 2, "other.w": 3}

    apply_key_fixes(checkpoint, fixes)

    assert checkpoint == {"a_new.w": 1, "prefix_a_new.w": 2, "other.w": 3}


def test_apply_key_fixes_keeps_a_converted_key_the_file_already_has() -> None:
    fixes = (KeyFix(old="a_old.", new="a_new.", example_key="a_old.x", issue=""),)
    checkpoint = {"a_old.w": 1, "a_new.w": 2}

    apply_key_fixes(checkpoint, fixes)

    assert checkpoint == {"a_new.w": 2}


def test_ltx2_converters_scope_combined_checkpoints_and_fix_ltx23_keys() -> None:
    pytest.importorskip("diffusers", reason="Uses Diffusers' single-file converters; run in the execution environment.")
    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES

    from modular_diffusion_nodes_library.misc.single_file_key_fixes import single_file_converter_fixes

    loadable_names = (
        "LTX2VideoTransformer3DModel",
        "AutoencoderKLLTX2Video",
        "AutoencoderKLLTX2Audio",
    )
    original_converters = {name: SINGLE_FILE_LOADABLE_CLASSES[name]["checkpoint_mapping_fn"] for name in loadable_names}

    checkpoint = {
        "model.diffusion_model.prompt_adaln_single.linear.bias": 1,
        "model.diffusion_model.audio_prompt_adaln_single.linear.bias": 2,
        "vae.decoder.up_blocks.7.conv.weight": 3,
        "vae.decoder.up_blocks.8.conv.weight": 4,
        "audio_vae.encoder.conv.weight": 5,
    }
    original_checkpoint = dict(checkpoint)

    with single_file_converter_fixes("LTX2VideoTransformer3DModel"):
        transformer = SINGLE_FILE_LOADABLE_CLASSES["LTX2VideoTransformer3DModel"]["checkpoint_mapping_fn"](
            checkpoint=checkpoint, config={}
        )
        video_vae = SINGLE_FILE_LOADABLE_CLASSES["AutoencoderKLLTX2Video"]["checkpoint_mapping_fn"](
            checkpoint=checkpoint, config={}
        )
        audio_vae = SINGLE_FILE_LOADABLE_CLASSES["AutoencoderKLLTX2Audio"]["checkpoint_mapping_fn"](
            checkpoint=checkpoint, config={}
        )

        assert all(
            SINGLE_FILE_LOADABLE_CLASSES[name]["checkpoint_mapping_fn"] is not original_converters[name]
            for name in loadable_names
        )

    assert all(
        SINGLE_FILE_LOADABLE_CLASSES[name]["checkpoint_mapping_fn"] is original_converters[name]
        for name in loadable_names
    )
    assert set(transformer) == {"prompt_adaln.linear.bias", "audio_prompt_adaln.linear.bias"}
    assert set(video_vae) == {
        "decoder.up_blocks.3.upsamplers.0.conv.weight",
        "decoder.up_blocks.3.conv.weight",
    }
    assert set(audio_vae) == {"encoder.conv.weight"}
    assert checkpoint == original_checkpoint


def test_ltx2_transformer_converter_accepts_a_component_only_checkpoint() -> None:
    pytest.importorskip("diffusers", reason="Uses Diffusers' single-file converters; run in the execution environment.")
    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES

    from modular_diffusion_nodes_library.misc.single_file_key_fixes import single_file_converter_fixes

    original_converter = SINGLE_FILE_LOADABLE_CLASSES["LTX2VideoTransformer3DModel"]["checkpoint_mapping_fn"]
    with single_file_converter_fixes("LTX2VideoTransformer3DModel"):
        converter = SINGLE_FILE_LOADABLE_CLASSES["LTX2VideoTransformer3DModel"]["checkpoint_mapping_fn"]
        converted = converter(checkpoint={"prompt_adaln_single.linear.bias": 1}, config={})

    assert SINGLE_FILE_LOADABLE_CLASSES["LTX2VideoTransformer3DModel"]["checkpoint_mapping_fn"] is original_converter
    assert converted == {"prompt_adaln.linear.bias": 1}


def test_single_file_converter_fixes_restore_original_converters_after_error() -> None:
    pytest.importorskip(
        "diffusers", reason="Uses Diffusers' single-file converter registry; run in the execution environment."
    )
    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES

    from modular_diffusion_nodes_library.misc.single_file_key_fixes import single_file_converter_fixes

    loadable_names = (
        "LTX2VideoTransformer3DModel",
        "AutoencoderKLLTX2Video",
        "AutoencoderKLLTX2Audio",
    )
    original_converters = {name: SINGLE_FILE_LOADABLE_CLASSES[name]["checkpoint_mapping_fn"] for name in loadable_names}

    with pytest.raises(RuntimeError, match="test error"):
        with single_file_converter_fixes("LTX2VideoTransformer3DModel"):
            raise RuntimeError("test error")

    assert all(
        SINGLE_FILE_LOADABLE_CLASSES[name]["checkpoint_mapping_fn"] is original_converters[name]
        for name in loadable_names
    )


def test_ltx23_weights_use_a_versioned_config_model_type() -> None:
    from modular_diffusion_nodes_library.misc.single_file_key_fixes import (
        CONFIG_MODEL_TYPE_OVERRIDES,
        adjust_single_file_config_model_type,
    )

    class LTX2Pipeline:
        pass

    class OtherPipeline:
        pass

    checkpoint = {"model.diffusion_model.prompt_adaln_single.linear.bias": 1}

    assert (
        adjust_single_file_config_model_type(LTX2Pipeline, checkpoint, "ltx2-dev")
        == CONFIG_MODEL_TYPE_OVERRIDES[0].model_type
    )
    assert adjust_single_file_config_model_type(LTX2Pipeline, {}, "ltx2-dev") == "ltx2-dev"
    assert adjust_single_file_config_model_type(OtherPipeline, checkpoint, "ltx2-dev") == "ltx2-dev"


@pytest.mark.parametrize(
    ("component_class", "fix"),
    [(name, fix) for name, component in COMPONENT_CONVERTERS.items() for fix in component.key_fixes],
    ids=lambda value: value if isinstance(value, str) else value.old,
)
def test_diffusers_has_not_fixed_the_key_yet(component_class: str, fix: KeyFix) -> None:
    """Fails once the pinned diffusers converts the key itself, which is the cue to delete the entry."""
    pytest.importorskip("diffusers", reason="Reads diffusers' converter; run in the execution environment.")
    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES

    convert = SINGLE_FILE_LOADABLE_CLASSES[component_class]["checkpoint_mapping_fn"]
    converted = convert(checkpoint={fix.example_key: 1}, config={})

    assert fix.example_key in converted, (
        f"diffusers now converts '{fix.example_key}' for {component_class} ({fix.issue}). "
        f"Delete this key fix and its test once Diffusers handles it."
    )


def test_registered_component_without_from_single_file_loads_from_checkpoint(monkeypatch) -> None:
    pytest.importorskip("diffusers", reason="Loads a real Diffusers Audio VAE; run in the execution environment.")
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_ltx2_audio import (
        AutoencoderKLLTX2Audio,  # type: ignore[reportPrivateImportUsage]
    )

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import ModelComponentArtifact
    from modular_diffusion_nodes_library.misc.single_file_key_fixes import single_file_converter_fixes

    config = {"base_channels": 8, "ch_mult": [1, 2], "num_res_blocks": 1, "resolution": 16, "mel_bins": 8}
    monkeypatch.setattr(AutoencoderKLLTX2Audio, "load_config", lambda *_args, **_kwargs: config)

    source = cast(Any, AutoencoderKLLTX2Audio.from_config(config))
    state = source.state_dict()
    checkpoint = {f"audio_vae.{k}": v for k, v in state.items() if not k.startswith("latents_")}
    checkpoint["audio_vae.per_channel_statistics.mean-of-means"] = state["latents_mean"]
    checkpoint["audio_vae.per_channel_statistics.std-of-means"] = state["latents_std"]

    with single_file_converter_fixes("AutoencoderKLLTX2Audio"):
        loaded = ModelComponentArtifact._load_component_from_single_file(  # noqa: SLF001
            component_cls=AutoencoderKLLTX2Audio,
            loadable_name="AutoencoderKLLTX2Audio",
            checkpoint=checkpoint,
            config_path=Path("unused.json"),
            torch_dtype=torch.float32,
        )

    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in state.items())
