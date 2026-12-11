from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch", reason="Uses execution dependencies; run in the execution environment.")
pytest.importorskip("diffusers", reason="Uses execution dependencies; run in the execution environment.")
pytest.importorskip("transformers", reason="Uses execution dependencies; run in the execution environment.")

from diffusers.pipelines.flux.pipeline_flux import FluxPipeline  # noqa: E402
from diffusers.pipelines.z_image.pipeline_z_image import ZImagePipeline  # noqa: E402
from transformers import AutoModel, CLIPTextModel, Qwen3Config, Qwen3Model  # noqa: E402

from modular_diffusion_nodes_library.artifact_utils.component_artifact import (  # noqa: E402
    ComponentSourceType,
    ModelComponentArtifact,
)
from modular_diffusion_nodes_library.artifact_utils.text_encoder_component_artifact import (  # noqa: E402
    TextEncoderComponentArtifact,
)
from modular_diffusion_nodes_library.component_loading.pipeline_type_registry import (  # noqa: E402
    get_loadable_component_class,
)


def test_single_file_key_fit_is_unknown_when_config_inspection_fails() -> None:
    import torch

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ModelComponentArtifact,
    )

    class _BrokenConfigComponent:
        @staticmethod
        def load_config(_config_path: str) -> dict[str, object]:
            msg = "invalid config"
            raise ValueError(msg)

    fit = ModelComponentArtifact._key_fit(  # noqa: SLF001
        component_cls=_BrokenConfigComponent,
        loadable_name="CLIPTextModel",
        config_path=Path("config.json"),
        checkpoint={"weight": torch.empty(1)},
    )

    assert fit is None


def _single_file_artifact(tmp_path: Path) -> ModelComponentArtifact:
    config_dir = tmp_path / "transformer"
    config_dir.mkdir()
    (config_dir / "config.json").write_text("{}")
    return ModelComponentArtifact(
        load_id="test",
        source_type=ComponentSourceType.SINGLE_FILE,
        component="transformer",
        file_path=str(tmp_path / "flux.safetensors"),
        config_source=str(config_dir),
    )


def _patch_single_file_load(monkeypatch: pytest.MonkeyPatch, *, error: Exception | None = None) -> None:
    from diffusers.loaders import single_file_utils
    from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel

    def _load_checkpoint(_path: str) -> dict[str, object]:
        return {}

    def _from_single_file(cls: type, *_args: object, **_kwargs: object) -> None:
        if error is not None:
            raise error

    monkeypatch.setattr(single_file_utils, "load_single_file_checkpoint", _load_checkpoint)
    monkeypatch.setattr(single_file_utils, "infer_diffusers_model_type", lambda _checkpoint: "flux")
    monkeypatch.setattr(FluxTransformer2DModel, "from_single_file", classmethod(_from_single_file))


def _single_file_error_text(tmp_path: Path) -> str:
    from modular_diffusion_nodes_library.component_loading.config_resolver import ConfigLoadError

    with pytest.raises(ConfigLoadError) as raised:
        _single_file_artifact(tmp_path).materialize(pipeline_cls=FluxPipeline, slot="transformer")
    return str(raised.value)


@pytest.mark.parametrize(
    "error",
    [
        ValueError("Unexpected x_embedder shape: (1, 2) when loading model."),
        KeyError("x_embedder.weight"),
        NotImplementedError("Cannot copy out of meta tensor; no data!"),
        OSError("Error no file named config.json found in directory."),
        "SingleFileComponentError",
    ],
)
def test_single_file_failure_that_fits_the_config_is_reported_as_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception | str
) -> None:
    from diffusers.loaders.single_file_utils import SingleFileComponentError

    if error == "SingleFileComponentError":
        error = SingleFileComponentError("Weights for this component appear to be missing in the checkpoint.")
    assert isinstance(error, Exception)
    _patch_single_file_load(monkeypatch, error=error)

    message = _single_file_error_text(tmp_path)

    assert "Could not load the transformer" in message
    assert "does not fit the config" in message
    assert str(error) not in message


def test_generic_pretrained_model_slot_resolves_to_auto_model() -> None:
    assert get_loadable_component_class(ZImagePipeline, "text_encoder") is AutoModel


def test_concrete_slot_keeps_its_annotated_class() -> None:
    assert get_loadable_component_class(FluxPipeline, "text_encoder") is CLIPTextModel


def test_z_image_text_encoder_loads_from_local_dir(tmp_path: Path) -> None:
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
    )
    Qwen3Model(config).save_pretrained(tmp_path)
    artifact = TextEncoderComponentArtifact(
        load_id="z-image-text-encoder",
        source_type=ComponentSourceType.LOCAL_DIR,
        component="text_encoder",
        file_path=str(tmp_path),
        torch_dtype="float32",
    )

    text_encoder = artifact.materialize(pipeline_cls=ZImagePipeline)

    assert isinstance(text_encoder, Qwen3Model)


def test_ltx2_gemma3_gguf_uses_its_nested_text_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from diffusers.pipelines.ltx2.pipeline_ltx2 import LTX2Pipeline
    from transformers import Gemma3ForConditionalGeneration, Gemma3TextConfig

    gguf_file = tmp_path / "gemma-3-12b-it-Q4_K_M.gguf"
    gguf_file.touch()
    text_config = Gemma3TextConfig(hidden_size=3840, num_hidden_layers=48)
    monkeypatch.setattr(
        Gemma3TextConfig,
        "from_pretrained",
        classmethod(lambda _cls, *_args, **_kwargs: text_config),
    )
    monkeypatch.setattr(
        Gemma3ForConditionalGeneration,
        "from_pretrained",
        classmethod(lambda _cls, _path, **kwargs: kwargs),
    )
    artifact = TextEncoderComponentArtifact(
        load_id="ltx2-gemma3-gguf",
        source_type=ComponentSourceType.SINGLE_FILE,
        component="text_encoder",
        file_path=str(gguf_file),
        torch_dtype="float32",
    )

    loaded_kwargs = artifact.materialize(pipeline_cls=LTX2Pipeline)
    config = loaded_kwargs["config"]

    assert loaded_kwargs["gguf_file"] == gguf_file.name
    assert (config.text_config.hidden_size, config.text_config.num_hidden_layers) == (3840, 48)


def test_single_file_config_comes_from_the_base_repo_before_the_default_repo(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import huggingface_hub
    from diffusers.loaders.single_file_utils import DIFFUSERS_DEFAULT_PIPELINE_PATHS

    from modular_diffusion_nodes_library.component_loading.config_resolver import KeyFit, resolve_config_path

    default_repo = DIFFUSERS_DEFAULT_PIPELINE_PATHS["ltx2-dev"]["pretrained_model_name_or_path"]
    cached_repos = {"org/base", default_repo}

    def fake_cache(repo_id: str, filename: str, revision: str | None = None) -> str | None:  # noqa: ARG001
        if repo_id in cached_repos and filename == "transformer/config.json":
            return str(tmp_path / repo_id / filename)
        return None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake_cache)

    def resolve() -> Path:
        return resolve_config_path("ltx2-dev", None, pipeline_slot="transformer", base_repo_id="org/base").path

    fit_paths: list[Path] = []

    def exact_fit(path: Path) -> KeyFit:
        fit_paths.append(path)
        return KeyFit(missing=0, unused=0)

    resolved = resolve_config_path(
        "ltx2-dev",
        None,
        pipeline_slot="transformer",
        base_repo_id="org/base",
        key_fit=exact_fit,
    )
    assert resolved.path == tmp_path / "org/base/transformer"
    assert fit_paths == [tmp_path / "org/base/transformer"]

    cached_repos.discard("org/base")
    assert resolve() == tmp_path / default_repo / "transformer"


def test_model_type_guess_is_limited_to_the_pipelines_own_types(monkeypatch: pytest.MonkeyPatch) -> None:
    import diffusers
    import diffusers.loaders.single_file_utils as single_file_utils

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ModelComponentArtifact,
    )
    from modular_diffusion_nodes_library.component_loading.pipeline_type_registry import model_types_for_pipeline

    artifact = ModelComponentArtifact(load_id="x", source_type=ComponentSourceType.SINGLE_FILE, component="transformer")

    def infer_for(pipeline_name: str, inferred_model_type: str) -> str | None:
        monkeypatch.setattr(single_file_utils, "infer_diffusers_model_type", lambda _checkpoint: inferred_model_type)
        return artifact._infer_single_file_model_type(  # noqa: SLF001
            pipeline_cls=getattr(diffusers, pipeline_name),
            model_types=model_types_for_pipeline(pipeline_name),
            checkpoint={},
        )

    # LTX-2 keys that diffusers guesses to be LTX-Video stay within the selected pipeline's variants.
    assert infer_for("LTX2Pipeline", "ltx-video-0.9.7") == "ltx2-dev"
    assert infer_for("LTXPipeline", "ltx-video-0.9.7") == "ltx-video-0.9.7"
    assert infer_for("FluxPipeline", "flux-schnell") == "flux-schnell"
    # Another pipeline's type or diffusers' fallback never selects another pipeline's config.
    assert infer_for("FluxPipeline", "flux-fill") == "flux-dev"
    assert infer_for("FluxPipeline", "v1") == "flux-dev"


#: (out, in) of each weight in a FLUX.1 file in the original (BFL) format, by key fragment. Full width, because
#: diffusers' converter splits fused weights at fixed widths. Only ever used for meta tensors.
_FLUX_BFL_SHAPES = {
    "time_in.in_layer": (3072, 256),
    "guidance_in.in_layer": (3072, 256),
    "vector_in.in_layer": (3072, 768),
    "out_layer": (3072, 3072),
    "txt_in": (3072, 4096),
    "img_in": (3072, 64),
    "_mod.lin": (18432, 3072),
    "qkv": (9216, 3072),
    "attn.proj": (3072, 3072),
    "mlp.0": (12288, 3072),
    "mlp.2": (3072, 12288),
    "linear1": (21504, 3072),
    "linear2": (3072, 15360),
    "modulation.lin": (9216, 3072),
    "adaLN_modulation.1": (6144, 3072),
    "final_layer.linear": (64, 3072),
}


def _flux_bfl_shape(key: str) -> tuple[int, ...]:
    if key.endswith("scale"):
        return (128,)
    out_features, in_features = next(shape for fragment, shape in _FLUX_BFL_SHAPES.items() if fragment in key)
    if key.endswith("bias"):
        return (out_features,)
    return (out_features, in_features)


def _flux_fit(tmp_path: Path, *, file_has_guidance: bool, config: dict[str, Any]) -> object:
    """Compare a one-block FLUX.1 file in the original (BFL) format with `config`."""
    import json

    import torch
    from diffusers.loaders.single_file_model import SINGLE_FILE_LOADABLE_CLASSES
    from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import ModelComponentArtifact

    class _KeyRecorder(dict):
        """Records the keys diffusers' converter asks for, so the file's key names follow the pinned version."""

        def pop(self, key: str, *_default: object) -> object:
            asked.append(key)
            return torch.empty(_flux_bfl_shape(key), device="meta")

    asked: list[str] = []
    block_keys = {"double_blocks.0.x": None, "single_blocks.0.x": None, "guidance_in.x": None}
    SINGLE_FILE_LOADABLE_CLASSES["FluxTransformer2DModel"]["checkpoint_mapping_fn"](
        checkpoint=_KeyRecorder(block_keys), config={}
    )
    checkpoint = {
        key: torch.empty(_flux_bfl_shape(key), device="meta")
        for key in asked
        if file_has_guidance or "guidance_in" not in key
    }
    (tmp_path / "config.json").write_text(json.dumps({"num_layers": 1, "num_single_layers": 1, **config}))
    return ModelComponentArtifact._key_fit(  # noqa: SLF001
        component_cls=FluxTransformer2DModel,
        loadable_name="FluxTransformer2DModel",
        config_path=tmp_path,
        checkpoint=checkpoint,
    )


def test_key_fit_tells_flux_variants_apart(tmp_path: Path) -> None:
    from modular_diffusion_nodes_library.component_loading.config_resolver import KeyFit

    dev, schnell = {"guidance_embeds": True}, {"guidance_embeds": False}

    assert _flux_fit(tmp_path, file_has_guidance=True, config=dev) == KeyFit(missing=0, unused=0)
    # A dev file with schnell's config loads, but its guidance weights are dropped.
    assert _flux_fit(tmp_path, file_has_guidance=True, config=schnell) == KeyFit(missing=0, unused=4)
    # A schnell file with dev's config cannot load: nothing fills the guidance embedder.
    assert _flux_fit(tmp_path, file_has_guidance=False, config=dev) == KeyFit(missing=4, unused=0)
    # A config for a smaller model: the names match, the shapes do not.
    smaller = _flux_fit(tmp_path, file_has_guidance=True, config={**dev, "num_attention_heads": 12})
    assert isinstance(smaller, KeyFit)
    assert smaller.missing > 0


@pytest.mark.parametrize(
    ("dev_downloaded", "loaded_with", "notice"),
    [
        (True, "black-forest-labs/FLUX.1-dev", "instead of the Build Pipeline's model"),
        (False, "black-forest-labs/FLUX.1-schnell", "may be poor or unpredictable"),
    ],
)
def test_flux_dev_file_in_a_schnell_build_loads_and_warns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    dev_downloaded: bool,  # noqa: FBT001
    loaded_with: str,
    notice: str,
) -> None:
    import huggingface_hub
    from diffusers.loaders import single_file_utils
    from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel

    from modular_diffusion_nodes_library.artifact_utils import component_artifact
    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        HFRepoRef,
        MaterializeContext,
        ModelComponentArtifact,
    )
    from modular_diffusion_nodes_library.component_loading.config_resolver import KeyFit
    from modular_diffusion_nodes_library.component_loading.pipeline_type_registry import model_types_for_pipeline

    schnell, dev = "black-forest-labs/FLUX.1-schnell", "black-forest-labs/FLUX.1-dev"
    cached = {schnell, dev} if dev_downloaded else {schnell}
    fits = {schnell: KeyFit(missing=0, unused=4), dev: KeyFit(missing=0, unused=0)}

    def repo_of(config_path: Path | str) -> str:
        return Path(config_path).relative_to(tmp_path).parent.as_posix()

    def fake_cache(repo_id: str, filename: str, revision: str | None = None) -> str | None:  # noqa: ARG001
        if repo_id in cached and filename == "transformer/config.json":
            return str(tmp_path / repo_id / filename)
        return None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", fake_cache)
    monkeypatch.setattr(single_file_utils, "load_single_file_checkpoint", lambda _path: {})
    monkeypatch.setattr(single_file_utils, "infer_diffusers_model_type", lambda _checkpoint: "flux-dev")
    monkeypatch.setattr(
        FluxTransformer2DModel, "from_single_file", classmethod(lambda _cls, *, config, **_kwargs: repo_of(config))
    )
    monkeypatch.setattr(
        ModelComponentArtifact, "_key_fit", staticmethod(lambda config_path, **_kwargs: fits[repo_of(config_path)])
    )
    # The stubbed loader returns a repo name, which has no tensors for the GGUF BF16 restore to walk.
    monkeypatch.setattr(component_artifact, "restore_bf16_gguf_tensors", lambda _component: 0)
    artifact = ModelComponentArtifact(
        load_id="x",
        source_type=ComponentSourceType.SINGLE_FILE,
        component="transformer",
        file_path=str(tmp_path / "flux1-dev-Q8.gguf"),
    )

    loaded = artifact.materialize(
        pipeline_cls=FluxPipeline,
        slot="transformer",
        context=MaterializeContext(base_repo=HFRepoRef(schnell), model_types=model_types_for_pipeline("FluxPipeline")),
    )

    assert loaded == loaded_with
    notices = [r.getMessage() for r in caplog.records if r.name.endswith("config_notices")]
    assert len(notices) == 1
    assert notice in notices[0]
