from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch", reason="Requires execution dependencies; run `make test/exec`.")
nn = torch.nn
pytest.importorskip("optimum.quanto", reason="Requires execution dependencies; run `make test/exec`.")
transformers = pytest.importorskip("transformers", reason="Requires execution dependencies; run `make test/exec`.")

from modular_diffusion_nodes_library.pipeline_persistence import packed_quant_io  # noqa: E402


def test_apply_packed_quant_reuses_loaded_slot_state(tmp_path, monkeypatch) -> None:
    component = nn.Linear(2, 2)
    pipe = SimpleNamespace(components={"transformer": component})
    slot_dir = tmp_path / "transformer"
    qmap = {"fc": {"weights": "qint8"}}
    packed_quant_io.write_quantization_map(slot_dir, qmap)
    state = {"fc.weight._data": torch.ones(2, 2)}
    load_state = Mock(return_value=state)
    requantize = Mock()

    monkeypatch.setattr(packed_quant_io, "load_slot_state_dict", load_state)
    monkeypatch.setattr("optimum.quanto.requantize", requantize)
    monkeypatch.setattr(packed_quant_io, "_assert_qmodules_frozen", Mock())

    applied = packed_quant_io.apply_packed_quant_from_folder(pipe, tmp_path)

    assert applied == ["transformer"]
    load_state.assert_called_once_with(slot_dir)
    requantize.assert_called_once_with(component, state, qmap, device=torch.device("cpu"))


_TINY_LAYER = {"num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 2}


def _tiny_gemma3() -> nn.Module:
    text_config = transformers.Gemma3TextConfig(
        **_TINY_LAYER, num_key_value_heads=1, head_dim=16, vocab_size=128, layer_types=["full_attention"]
    )
    vision_config = {**_TINY_LAYER, "image_size": 28, "patch_size": 14}
    config = transformers.Gemma3Config(text_config=text_config, vision_config=vision_config, mm_tokens_per_image=4)
    return transformers.Gemma3ForConditionalGeneration(config)


def _tiny_gemma4_unified() -> nn.Module:
    text_config = {
        **_TINY_LAYER,
        "num_key_value_heads": 1,
        "num_global_key_value_heads": 1,
        "head_dim": 16,
        "global_head_dim": 16,
        "vocab_size": 128,
        "vocab_size_per_layer_input": 128,
        "hidden_size_per_layer_input": 0,
        "layer_types": ["full_attention"],
    }
    vision_config = {
        **_TINY_LAYER,
        "num_key_value_heads": 1,
        "head_dim": 16,
        "mm_embed_dim": 32,
        "mm_posemb_size": 4,
        "output_proj_dims": 32,
        "patch_size": 2,
    }
    config = transformers.Gemma4UnifiedConfig(text_config=text_config, vision_config=vision_config, audio_config=None)
    return transformers.Gemma4UnifiedForConditionalGeneration(config)


@pytest.mark.parametrize(
    ("build_model", "renamed_layer", "saved_layer"),
    [
        # LTX 2.0-2.3 text encoder: save_pretrained writes the language model as `language_model.model.*`.
        (
            _tiny_gemma3,
            "model.language_model.layers.0.self_attn.q_proj",
            "language_model.model.layers.0.self_attn.q_proj",
        ),
        # LTX 2.5 text encoder: save_pretrained writes two vision embedder layers under older names.
        (_tiny_gemma4_unified, "model.embed_vision.patch_dense", "model.vision_embedder.patch_dense"),
    ],
    ids=["gemma3", "gemma4-unified"],
)
def test_requantize_restores_layers_saved_under_original_checkpoint_names(
    tmp_path, build_model, renamed_layer, saved_layer
) -> None:
    from optimum.quanto import freeze, qint8, quantize

    torch.manual_seed(0)
    saved = build_model()
    # The same call `_quantize_diffusion_pipeline` makes on every pipeline component.
    quantize(saved, weights=qint8, exclude=["proj_out"])
    freeze(saved)
    saved.save_pretrained(tmp_path)
    packed_quant_io.write_quantization_map(tmp_path, packed_quant_io.component_quantization_map(saved))
    on_disk = packed_quant_io.load_slot_state_dict(tmp_path)
    # Precondition: transformers still renames this layer on save, which is what broke the reload.
    assert f"{saved_layer}.weight._data" in on_disk
    assert f"{renamed_layer}.weight._data" not in on_disk

    torch.manual_seed(1)
    restored = build_model()
    packed_quant_io.requantize_component(restored, tmp_path)

    restored_weight = restored.get_submodule(renamed_layer).weight
    saved_weight = saved.get_submodule(renamed_layer).weight
    assert torch.equal(restored_weight._data, saved_weight._data)
    assert torch.equal(restored_weight._scale, saved_weight._scale)
