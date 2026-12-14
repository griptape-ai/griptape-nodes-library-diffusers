from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import yaml

from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
    ComponentArtifact,
    ComponentSourceType,
    HFRepoRef,
    ModelComponentArtifact,
)
from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import (
    ControlNetDiffusionPipelineArtifact,
    DiffusionPipelineArtifact,
)
from modular_diffusion_nodes_library.artifact_utils.scheduler_component_artifact import SchedulerComponentArtifact
from modular_diffusion_nodes_library.artifact_utils.text_encoder_component_artifact import TextEncoderComponentArtifact
from modular_diffusion_nodes_library.artifact_utils.tokenizer_component_artifact import TokenizerComponentArtifact
from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModularDiffusionPipelineTypePipelineParameters,
)
from modular_diffusion_nodes_library.pipeline_persistence import pipeline_recipe
from modular_diffusion_nodes_library.pipeline_persistence.pipeline_baking import (
    _write_baked_config,
    make_baked_artifact,
)
from modular_diffusion_nodes_library.pipeline_persistence.pipeline_recipe import (
    deserialize_pipeline_artifact,
    format_pipeline_artifact_summary,
    serialize_pipeline_artifact,
    validate_pipeline_recipe_dependencies,
)
from modular_diffusion_nodes_library.standard_parameters.flux3_parameters import (
    Flux3DistilledPipelineParameters,
    Flux3PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.ltx2_parameters import LTX2PipelineParameters
from modular_diffusion_nodes_library.standard_parameters.minimax_h3_parameters import MiniMaxH3PipelineParameters
from modular_diffusion_nodes_library.standard_parameters.minimax_h3_ref2va_parameters import (
    MiniMaxH3Ref2VAPipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.qwen_image21_parameters import (
    QwenImage21PipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.wan_animate_2_parameters import (
    WanAnimate2PipelineParameters,
)
from modular_diffusion_nodes_library.utils.lora_apply_utils import (
    LoraPipelineRuntimeAdapterStep,
    lora_adapter_name,
)
from modular_diffusion_nodes_library.utils.lora_spec import LoraSpec
from modular_diffusion_nodes_library.utils.pipeline_runtime_adapter_step import PipelineRuntimeAdapterStep
from tests.pipeline_type_cases import STANDARD_PIPELINE_TYPE, selectable_pipeline_types


def test_serialize_base_pipeline_artifact() -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        builder_module="test.module",
        builder_class_name="TestParameters",
        build_data={"repo_id": "org/model", "revision": "commit-hash"},
        loras={"/tmp/style.safetensors": 0.8},
        optimization_kwargs={"vae_slicing": True},
    )

    serialized = serialize_pipeline_artifact(artifact)
    document = yaml.safe_load(serialized)

    assert serialized.startswith("schema_version: 1\npipeline_name: TestPipeline\n")
    assert document == {
        "schema_version": 1,
        "pipeline_name": "TestPipeline",
        "builder_module": "test.module",
        "builder_class_name": "TestParameters",
        "build_data": {"repo_id": "org/model", "revision": "commit-hash"},
        "loras": {"/tmp/style.safetensors": 0.8},
        "runtime_loras": [],
        "optimization": {"vae_slicing": True},
        "is_prequantized": False,
        "supports_layerwise_casting": True,
        "requires_device_map": False,
    }


def test_recipe_safe_only_maps_absolute_string_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    absolute_path = "/workspace/project/models/model.safetensors"
    macro_path = "{project_dir}/models/model.safetensors"
    mapped_values: list[str] = []

    def map_absolute_path(value: str) -> str:
        mapped_values.append(value)
        return macro_path

    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.resolve_path_to_macro",
        map_absolute_path,
    )
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.expand_path_macros",
        lambda value: absolute_path if value == macro_path else value,
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        builder_module="test.module",
        builder_class_name="TestParameters",
        build_data={
            "repo_id": "org/model",
            "revision": "commit-hash",
            "relative_path": "models/model.safetensors",
            "checkpoint": absolute_path,
        },
        optimization_kwargs={
            "memory_optimization_strategy": "Manual",
            "quantization_mode": "None",
        },
    )

    serialized = serialize_pipeline_artifact(artifact)
    document = yaml.safe_load(serialized)
    loaded = deserialize_pipeline_artifact(serialized)

    assert mapped_values == [absolute_path]
    assert document["build_data"] == {
        "repo_id": "org/model",
        "revision": "commit-hash",
        "relative_path": "models/model.safetensors",
        "checkpoint": macro_path,
    }
    assert document["optimization"] == {
        "memory_optimization_strategy": "Manual",
        "quantization_mode": "None",
    }
    assert loaded.build_data == artifact.build_data
    assert loaded.optimization_kwargs == artifact.optimization_kwargs


def test_recipe_safe_preserves_existing_macro_string_path(monkeypatch: pytest.MonkeyPatch) -> None:
    macro_path = "{project_dir}/models/model.safetensors"
    absolute_path = "/workspace/project/models/model.safetensors"

    def fail_if_remapped(value: str) -> str:
        pytest.fail(f"Existing macro path was remapped: {value}")

    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.resolve_path_to_macro",
        fail_if_remapped,
    )
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.expand_path_macros",
        lambda value: absolute_path if value == macro_path else value,
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        builder_module="test.module",
        builder_class_name="TestParameters",
        build_data={"checkpoint": macro_path},
    )

    serialized = serialize_pipeline_artifact(artifact)
    loaded = deserialize_pipeline_artifact(serialized)

    assert yaml.safe_load(serialized)["build_data"]["checkpoint"] == macro_path
    assert loaded.build_data["checkpoint"] == absolute_path


def test_serialize_pipeline_with_build_data_error_is_refused() -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        build_data_error="Model parameters are invalid.",
    )

    with pytest.raises(
        ValueError,
        match=r"Pipeline cannot be saved because its build data is unavailable: Model parameters are invalid\.",
    ):
        serialize_pipeline_artifact(artifact)


def test_config_only_and_baked_manifests_share_artifact_shape(tmp_path) -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        builder_module=STANDARD_PIPELINE_TYPE.__module__,
        builder_class_name=STANDARD_PIPELINE_TYPE.__name__,
        build_data={"repo_id": "org/model", "revision": "commit-hash"},
        optimization_kwargs={"vae_slicing": True},
    )
    config_only = yaml.safe_load(serialize_pipeline_artifact(artifact))
    _write_baked_config(tmp_path, artifact, "float16", packed_quant_slots=["unet"])
    baked = yaml.safe_load((tmp_path / "baked-config.yaml").read_text(encoding="utf-8"))

    common_keys = (
        "pipeline_name",
        "builder_module",
        "builder_class_name",
        "optimization",
        "supports_layerwise_casting",
        "requires_device_map",
    )
    assert {key: baked[key] for key in common_keys} == {key: config_only[key] for key in common_keys}
    assert baked["torch_dtype"] == "float16"
    assert baked["baked_quantization_mode"] is None
    assert baked["packed_quant_slots"] == ["unet"]


@pytest.mark.parametrize(
    ("pipeline_type_cls", "key"),
    [(LTX2PipelineParameters, "is_distilled"), (QwenImage21PipelineParameters, "is_turbo")],
)
@pytest.mark.parametrize("value", [False, True])
def test_baked_artifact_preserves_allowlisted_runtime_metadata(
    tmp_path, *, pipeline_type_cls: type, key: str, value: bool
) -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name=pipeline_type_cls.pipeline_name(),
        config_hash="pipeline-hash",
        builder_module=pipeline_type_cls.__module__,
        builder_class_name=pipeline_type_cls.__name__,
        build_data={
            "base_repo_id": "org/model",
            "base_revision": "commit-hash",
            key: value,
        },
    )

    baked_config = artifact.to_baked_config_dict()
    loaded = DiffusionPipelineArtifact.from_baked_config_dict(
        baked_config,
        baked_path=tmp_path,
        config_hash="baked-hash",
    )

    assert baked_config["runtime_metadata"] == {key: value}
    assert loaded.metadata["build_data"][key] is value
    assert "base_repo_id" not in loaded.build_data
    assert "base_revision" not in loaded.build_data


def test_baked_artifact_rejects_invalid_runtime_metadata(tmp_path) -> None:
    with pytest.raises(ValueError, match="Baked pipeline is_distilled runtime metadata must be a boolean"):
        DiffusionPipelineArtifact.from_baked_config_dict(
            {
                "pipeline_name": "LTX2Pipeline",
                "builder_module": "test.module",
                "builder_class_name": "LTX2Parameters",
                "optimization": {},
                "runtime_metadata": {"is_distilled": "true"},
                "supports_layerwise_casting": True,
                "requires_device_map": False,
            },
            baked_path=tmp_path,
            config_hash="baked-hash",
        )


def test_baked_artifact_rejects_invalid_runtime_metadata_on_save() -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="LTX2Pipeline",
        build_data={"is_distilled": "true"},
    )

    with pytest.raises(ValueError, match="Pipeline is_distilled runtime metadata must be a boolean"):
        artifact.to_baked_config_dict()


def test_serialize_controlnet_pipeline_artifact_is_refused() -> None:
    base_artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="base-hash",
        builder_module="test.module",
        builder_class_name="TestParameters",
    )
    artifact = ControlNetDiffusionPipelineArtifact(
        base_artifact=base_artifact,
        controlnet_models=["org/controlnet"],
        config_hash="controlnet-hash",
    )

    recovery = "Save the base pipeline and reconnect ControlNet after loading"
    with pytest.raises(ValueError, match=recovery):
        serialize_pipeline_artifact(artifact)
    with pytest.raises(ValueError, match=recovery):
        artifact.check_full_pipeline_bake_policy()


def _artifact_built_by(
    pipeline_type_cls: type[ModularDiffusionPipelineTypePipelineParameters], *, is_prequantized: bool = False
) -> DiffusionPipelineArtifact:
    return DiffusionPipelineArtifact(
        pipeline_name=pipeline_type_cls.pipeline_name(),
        builder_module=pipeline_type_cls.__module__,
        builder_class_name=pipeline_type_cls.__name__,
        is_prequantized=is_prequantized,
    )


# Written out by hand, so that these tests do not ask the code they test which pipeline types are modular.
_MODULAR_PIPELINE_TYPES = [
    Flux3PipelineParameters,
    Flux3DistilledPipelineParameters,
    WanAnimate2PipelineParameters,
    MiniMaxH3PipelineParameters,
    MiniMaxH3Ref2VAPipelineParameters,
]


@pytest.mark.parametrize(
    ("case_id", "pipeline_type_cls"), selectable_pipeline_types(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_full_pipeline_policy_refuses_exactly_the_modular_pipeline_types(
    case_id: str, pipeline_type_cls: type[ModularDiffusionPipelineTypePipelineParameters]
) -> None:
    if pipeline_type_cls not in _MODULAR_PIPELINE_TYPES:
        _artifact_built_by(pipeline_type_cls).check_full_pipeline_bake_policy()
        return
    # The modular pipeline types also report themselves as pre-quantised, which is not why they are refused.
    artifact = _artifact_built_by(pipeline_type_cls, is_prequantized=True)
    refusal = f"doesn't support modular pipelines yet, and {pipeline_type_cls.pipeline_name()} is one"
    with pytest.raises(ValueError, match=refusal):
        artifact.check_full_pipeline_bake_policy()


@pytest.mark.parametrize("pipeline_type_cls", _MODULAR_PIPELINE_TYPES, ids=lambda cls: cls.__name__)
def test_full_pipeline_folder_of_a_modular_pipeline_type_is_refused(
    tmp_path, pipeline_type_cls: type[ModularDiffusionPipelineTypePipelineParameters]
) -> None:
    # Save Pipeline refuses to write this folder, so write one for a standard pipeline type and rename its builder.
    (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    _write_baked_config(tmp_path, _artifact_built_by(STANDARD_PIPELINE_TYPE), "float16")
    config_path = tmp_path / "baked-config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(
        pipeline_name=pipeline_type_cls.pipeline_name(),
        builder_module=pipeline_type_cls.__module__,
        builder_class_name=pipeline_type_cls.__name__,
    )
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    refusal = f"Full Pipeline folder for {pipeline_type_cls.pipeline_name()}. Failed because Full Pipeline doesn't"
    with pytest.raises(ValueError, match=refusal):
        make_baked_artifact(tmp_path)


@pytest.mark.parametrize(
    ("builder_module", "builder_class_name"),
    [
        ("test.module", "TestParameters"),  # no such module
        ("os", "TestParameters"),  # no such class
        ("os", "path"),  # not a pipeline type
    ],
)
def test_full_pipeline_policy_reports_an_unusable_pipeline_type(builder_module: str, builder_class_name: str) -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        builder_module=builder_module,
        builder_class_name=builder_class_name,
    )

    unusable = rf"{builder_module}\.{builder_class_name} could not be used as its pipeline type"
    with pytest.raises(ValueError, match=unusable):
        artifact.check_full_pipeline_bake_policy()


def _with_runtime_lora(
    artifact: DiffusionPipelineArtifact, path: str, weight: float = 1.0
) -> DiffusionPipelineArtifact:
    step = LoraPipelineRuntimeAdapterStep({path: LoraSpec(path=path, weight=weight)})
    return artifact.with_additional_runtime_adapter_steps([step])


def test_runtime_loras_round_trip_through_recipe() -> None:
    artifact = _with_runtime_lora(
        DiffusionPipelineArtifact(
            pipeline_name="TestPipeline", config_hash="base-hash", loras={"/tmp/style.safetensors": 0.8}
        ),
        "/tmp/hdr-ic-lora.safetensors",
        weight=0.9,
    )

    document = yaml.safe_load(serialize_pipeline_artifact(artifact))
    loaded = deserialize_pipeline_artifact(serialize_pipeline_artifact(artifact))

    assert document["runtime_loras"] == [{"path": "/tmp/hdr-ic-lora.safetensors", "weight": 0.9}]
    assert loaded.config_hash is not None
    assert loaded.loras == {"/tmp/style.safetensors": 0.8}
    assert loaded.runtime_loras() == {
        "/tmp/hdr-ic-lora.safetensors": LoraSpec(path="/tmp/hdr-ic-lora.safetensors", weight=0.9)
    }
    (step,) = loaded.runtime_adapter_steps()
    assert isinstance(step, LoraPipelineRuntimeAdapterStep)


def test_runtime_lora_recipe_preserves_macro_path() -> None:
    artifact = _with_runtime_lora(
        DiffusionPipelineArtifact(pipeline_name="TestPipeline", config_hash="base-hash"),
        "{project_dir}/loras/style.safetensors",
        weight=0.75,
    )

    document = yaml.safe_load(serialize_pipeline_artifact(artifact))

    assert document["runtime_loras"] == [
        {
            "path": "{project_dir}/loras/style.safetensors",
            "weight": 0.75,
        }
    ]


def test_fused_lora_recipe_round_trips_macro_path_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    absolute_path = "/workspace/project/loras/style.safetensors"
    macro_path = "{project_dir}/loras/style.safetensors"
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.resolve_path_to_macro",
        lambda value: macro_path if value == absolute_path else value,
    )
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.expand_path_macros",
        lambda value: absolute_path if value == macro_path else value,
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        loras={absolute_path: 0.75},
    )

    serialized = serialize_pipeline_artifact(artifact)
    loaded = deserialize_pipeline_artifact(serialized)

    assert yaml.safe_load(serialized)["loras"] == {macro_path: 0.75}
    assert loaded.loras == {absolute_path: 0.75}


def test_fused_lora_recipe_rejects_paths_that_collide_after_macro_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    macro_path = "{project_dir}/loras/style.safetensors"
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.resolve_path_to_macro",
        lambda _value: macro_path,
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        loras={"/workspace/a.safetensors": 0.5, "/workspace/b.safetensors": 0.75},
    )

    with pytest.raises(ValueError, match="both map to recipe path"):
        serialize_pipeline_artifact(artifact)


def test_fused_lora_recipe_rejects_paths_that_collide_after_macro_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expanded_path = "/workspace/project/loras/style.safetensors"
    document = yaml.safe_load(serialize_pipeline_artifact(DiffusionPipelineArtifact(pipeline_name="TestPipeline")))
    document["loras"] = {
        "{project_dir}/loras/style.safetensors": 0.5,
        expanded_path: 0.75,
    }
    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.expand_path_macros",
        lambda _value: expanded_path,
    )

    with pytest.raises(ValueError, match="both expand to"):
        deserialize_pipeline_artifact(yaml.safe_dump(document))


def _cache_identity_artifact() -> DiffusionPipelineArtifact:
    return DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        builder_module="test.module",
        builder_class_name="TestBuilder",
        build_data={"base_repo_id": "org/model", "revision": "revision-a"},
        loras={"/models/style.safetensors": 0.8},
        optimization_kwargs={"vae_slicing": False},
    )


def test_identical_recipes_derive_same_nonempty_cache_identity() -> None:
    serialized = serialize_pipeline_artifact(_cache_identity_artifact())

    first = deserialize_pipeline_artifact(serialized)
    second = deserialize_pipeline_artifact(serialized)

    assert first.config_hash is not None
    assert first.config_hash == second.config_hash


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("build_data", "base_repo_id"), "org/edited-model"),
        (("build_data", "revision"), "revision-b"),
        (("optimization", "vae_slicing"), True),
        (("loras", "/models/style.safetensors"), 0.25),
        (("builder_module",), "edited.module"),
        (("builder_class_name",), "EditedBuilder"),
    ],
)
def test_edited_recipe_build_inputs_change_cache_identity(path: tuple[str, ...], value: object) -> None:
    document = yaml.safe_load(serialize_pipeline_artifact(_cache_identity_artifact()))
    original = deserialize_pipeline_artifact(yaml.safe_dump(document))
    target = document
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    edited = deserialize_pipeline_artifact(yaml.safe_dump(document))

    assert original.config_hash != edited.config_hash


def test_edited_component_override_changes_cache_identity() -> None:
    override = ModelComponentArtifact(
        source_type=ComponentSourceType.HF_REPO,
        component="unet",
        repo_ref=HFRepoRef(repo_id="org/original", revision="revision-a", subfolder="unet"),
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        builder_module="test.module",
        builder_class_name="TestBuilder",
        build_data={"_component_overrides": {"unet": override}},
    )
    document = yaml.safe_load(serialize_pipeline_artifact(artifact))
    original = deserialize_pipeline_artifact(yaml.safe_dump(document))
    document["build_data"]["_component_overrides"]["unet"]["repo_ref"]["repo_id"] = "org/edited"

    edited = deserialize_pipeline_artifact(yaml.safe_dump(document))

    assert original.config_hash != edited.config_hash


def test_component_override_mapping_order_does_not_change_cache_identity() -> None:
    def cache_identity(text_config: dict[str, int]) -> str | None:
        override = SchedulerComponentArtifact(
            source_type=ComponentSourceType.RAW_CONFIG,
            component="scheduler",
            scheduler_class="TestScheduler",
            text_config=text_config,
        )
        artifact = DiffusionPipelineArtifact(
            pipeline_name="TestPipeline",
            builder_module="test.module",
            builder_class_name="TestBuilder",
            build_data={"_component_overrides": {"scheduler": override}},
        )
        return deserialize_pipeline_artifact(serialize_pipeline_artifact(artifact)).config_hash

    original = cache_identity({"alpha": 1, "beta": 2})
    reordered = cache_identity({"beta": 2, "alpha": 1})
    edited = cache_identity({"alpha": 1, "beta": 3})

    assert original is not None
    assert original == reordered
    assert original != edited


def test_runtime_lora_edits_share_base_cache_identity() -> None:
    document = yaml.safe_load(serialize_pipeline_artifact(_cache_identity_artifact()))
    original = deserialize_pipeline_artifact(yaml.safe_dump(document))
    document["runtime_loras"] = [{"path": "/models/runtime.safetensors", "weight": 0.5}]

    edited = deserialize_pipeline_artifact(yaml.safe_dump(document))

    assert original.config_hash == edited.config_hash


def test_recipe_without_runtime_loras_loads_with_none() -> None:
    document = yaml.safe_load(
        serialize_pipeline_artifact(DiffusionPipelineArtifact(pipeline_name="TestPipeline", config_hash="h"))
    )
    del document["runtime_loras"]

    assert deserialize_pipeline_artifact(yaml.safe_dump(document)).runtime_adapter_steps() == []


def test_serialize_chained_lora_pipeline_nodes_is_refused() -> None:
    artifact = _with_runtime_lora(
        _with_runtime_lora(DiffusionPipelineArtifact(pipeline_name="TestPipeline"), "/tmp/a.safetensors"),
        "/tmp/b.safetensors",
    )

    with pytest.raises(ValueError, match="more than one LoRA Pipeline node"):
        serialize_pipeline_artifact(artifact)


def test_serialize_non_lora_runtime_adapter_is_refused() -> None:
    class _OtherStep(PipelineRuntimeAdapterStep):
        KIND = "other_adapter"

        def _metadata(self) -> dict:
            return {}

        @classmethod
        def _from_metadata(cls, data: dict) -> "_OtherStep":
            return cls()

        @contextmanager
        def activate(self, pipe: Any, *, node_name: str | None = None) -> Iterator[Any]:
            yield pipe

    artifact = DiffusionPipelineArtifact(pipeline_name="TestPipeline").with_additional_runtime_adapter_steps(
        [_OtherStep()]
    )

    with pytest.raises(ValueError, match="'other_adapter' runtime adapter cannot be saved"):
        serialize_pipeline_artifact(artifact)


def test_deserialize_pipeline_artifact_round_trip() -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        builder_module="test.module",
        builder_class_name="TestParameters",
        build_data={"repo_id": "org/model", "revision": "commit-hash"},
        loras={"/tmp/style.safetensors": 0.8},
        optimization_kwargs={"vae_slicing": True},
    )

    loaded_artifact = deserialize_pipeline_artifact(serialize_pipeline_artifact(artifact))

    assert loaded_artifact.to_recipe_dict() == artifact.to_recipe_dict()
    assert loaded_artifact.config_hash is not None


def test_pipeline_artifact_recipe_dict_round_trips_directly() -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        builder_module="test.module",
        builder_class_name="TestParameters",
        build_data={"repo_id": "org/model", "revision": "commit-hash"},
        loras={"/tmp/style.safetensors": 0.8},
        optimization_kwargs={"vae_slicing": True},
    )

    loaded_artifact = DiffusionPipelineArtifact.from_recipe_dict(artifact.to_recipe_dict())

    assert loaded_artifact.to_recipe_dict() == artifact.to_recipe_dict()
    assert loaded_artifact.config_hash is not None


def test_pipeline_artifact_with_optimization_overrides_updates_cache_identity() -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        optimization_kwargs={"vae_slicing": False, "quantization_mode": "int8"},
    )

    updated = artifact.with_optimization_overrides({"vae_slicing": True})

    assert artifact.optimization_kwargs == {"vae_slicing": False, "quantization_mode": "int8"}
    assert updated.optimization_kwargs == {"vae_slicing": True, "quantization_mode": "int8"}
    assert updated.config_hash != artifact.config_hash
    assert artifact.with_optimization_overrides({}) is artifact


def test_component_artifact_recipe_dict_round_trips_directly() -> None:
    override = ModelComponentArtifact(
        source_type=ComponentSourceType.HF_REPO,
        component="unet",
        repo_ref=HFRepoRef(repo_id="org/model", revision="commit-hash", subfolder="unet"),
    )

    recipe = override.to_recipe_dict()
    loaded = ComponentArtifact.from_recipe_dict(recipe)

    assert "load_id" not in recipe
    assert loaded == override
    assert loaded.load_id == override.load_id


def test_component_artifact_recipe_omits_absent_provenance_fields() -> None:
    override = ModelComponentArtifact(
        source_type=ComponentSourceType.HF_REPO,
        component="vae",
        repo_ref=HFRepoRef(repo_id="org/model"),
    )

    recipe = override.to_recipe_dict()

    assert recipe["repo_ref"] == {"repo_id": "org/model"}
    assert "file_path" not in recipe
    assert "config_source" not in recipe


@pytest.mark.parametrize(
    ("override", "present_key", "absent_keys"),
    [
        (
            SchedulerComponentArtifact(
                source_type=ComponentSourceType.HF_REPO,
                component="scheduler",
                scheduler_class="TestScheduler",
                repo_ref=HFRepoRef(repo_id="org/model"),
            ),
            "repo_ref",
            {"config_source", "text_config"},
        ),
        (
            SchedulerComponentArtifact(
                source_type=ComponentSourceType.LOCAL_DIR,
                component="scheduler",
                scheduler_class="TestScheduler",
                config_source="/models/scheduler_config.json",
            ),
            "config_source",
            {"repo_ref", "text_config"},
        ),
        (
            SchedulerComponentArtifact(
                source_type=ComponentSourceType.RAW_CONFIG,
                component="scheduler",
                scheduler_class="TestScheduler",
                text_config={},
            ),
            "text_config",
            {"config_source", "repo_ref"},
        ),
    ],
)
def test_scheduler_recipe_emits_only_active_source(
    override: SchedulerComponentArtifact,
    present_key: str,
    absent_keys: set[str],
) -> None:
    recipe = override.to_recipe_dict()

    assert present_key in recipe
    assert absent_keys.isdisjoint(recipe)


def test_component_artifact_recipe_normalizes_local_config_directory(tmp_path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text("{}\n", encoding="utf-8")
    override = ModelComponentArtifact(
        source_type=ComponentSourceType.SINGLE_FILE,
        component="unet",
        file_path="/models/unet.gguf",
        config_source=str(tmp_path),
    )

    recipe = override.to_recipe_dict()
    file_override = ModelComponentArtifact(
        source_type=ComponentSourceType.SINGLE_FILE,
        component="unet",
        file_path="/models/unet.gguf",
        config_source=str(config_file),
    )

    assert recipe["config_source"] == str(config_file)
    assert override.load_id == file_override.load_id


def test_component_artifact_identity_includes_materialization_fields() -> None:
    base = ModelComponentArtifact(
        source_type=ComponentSourceType.HF_REPO,
        component="unet",
        torch_dtype="bfloat16",
        repo_ref=HFRepoRef(repo_id="org/model", revision="revision-a", subfolder="unet"),
    )
    variants = [
        ModelComponentArtifact(
            source_type=ComponentSourceType.HF_REPO,
            component="transformer",
            torch_dtype="bfloat16",
            repo_ref=base.repo_ref,
        ),
        ModelComponentArtifact(
            source_type=ComponentSourceType.HF_REPO,
            component="unet",
            torch_dtype="float16",
            repo_ref=base.repo_ref,
        ),
        TextEncoderComponentArtifact(
            source_type=ComponentSourceType.HF_REPO,
            component="unet",
            torch_dtype="bfloat16",
            repo_ref=base.repo_ref,
        ),
        ModelComponentArtifact(
            source_type=ComponentSourceType.HF_REPO,
            component="unet",
            torch_dtype="bfloat16",
            repo_ref=HFRepoRef(repo_id="org/model", revision="revision-b", subfolder="unet"),
        ),
    ]

    assert len({base.load_id, *(variant.load_id for variant in variants)}) == len(variants) + 1


def test_scheduler_component_identity_is_canonical(tmp_path) -> None:
    config_file = tmp_path / "scheduler_config.json"
    config_file.write_text("{}\n", encoding="utf-8")
    original = SchedulerComponentArtifact(
        source_type=ComponentSourceType.RAW_CONFIG,
        component="scheduler",
        scheduler_class="TestScheduler",
        text_config={"alpha": 1, "nested": {"beta": 2, "gamma": 3}},
    )
    reordered = SchedulerComponentArtifact(
        source_type=ComponentSourceType.RAW_CONFIG,
        component="scheduler",
        scheduler_class="TestScheduler",
        text_config={"nested": {"gamma": 3, "beta": 2}, "alpha": 1},
    )
    edited = SchedulerComponentArtifact(
        source_type=ComponentSourceType.RAW_CONFIG,
        component="scheduler",
        scheduler_class="TestScheduler",
        text_config={"alpha": 1, "nested": {"beta": 2, "gamma": 4}},
    )
    directory = SchedulerComponentArtifact(
        source_type=ComponentSourceType.LOCAL_DIR,
        component="scheduler",
        scheduler_class="TestScheduler",
        config_source=str(tmp_path),
    )
    file = SchedulerComponentArtifact(
        source_type=ComponentSourceType.LOCAL_DIR,
        component="scheduler",
        scheduler_class="TestScheduler",
        config_source=str(config_file),
    )

    assert original.load_id == reordered.load_id
    assert original.load_id != edited.load_id
    assert directory.load_id == file.load_id
    assert directory.to_recipe_dict()["config_source"] == str(config_file)


def test_component_artifact_recipe_preserves_config_repo_id(monkeypatch: pytest.MonkeyPatch) -> None:
    mapped_values: list[str] = []

    def record_mapped_path(value: str) -> str:
        mapped_values.append(value)
        return value

    monkeypatch.setattr(
        "modular_diffusion_nodes_library.pipeline_persistence.recipe_codec.resolve_path_to_macro",
        record_mapped_path,
    )
    override = ModelComponentArtifact(
        source_type=ComponentSourceType.SINGLE_FILE,
        component="unet",
        file_path="/models/unet.gguf",
        config_source="org/model",
    )

    assert override.to_recipe_dict()["config_source"] == "org/model"
    assert mapped_values == ["/models/unet.gguf"]


def test_deserialize_pipeline_artifact_round_trips_component_overrides() -> None:
    override = ModelComponentArtifact(
        source_type=ComponentSourceType.HF_REPO,
        component="unet",
        repo_ref=HFRepoRef(repo_id="org/model", revision="commit-hash", subfolder="unet"),
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        builder_module="test.module",
        builder_class_name="TestParameters",
        build_data={"_component_overrides": {"unet": override}},
    )

    loaded_artifact = deserialize_pipeline_artifact(serialize_pipeline_artifact(artifact))

    assert loaded_artifact.to_recipe_dict() == artifact.to_recipe_dict()
    assert loaded_artifact.config_hash is not None


@pytest.mark.parametrize(
    ("slot", "override"),
    [
        pytest.param(
            "transformer",
            ModelComponentArtifact(
                source_type=ComponentSourceType.HF_REPO,
                component="transformer",
                repo_ref=HFRepoRef(repo_id="org/model", revision="model-revision", subfolder="transformer"),
            ),
            id="model",
        ),
        pytest.param(
            "text_encoder",
            TextEncoderComponentArtifact(
                source_type=ComponentSourceType.SINGLE_FILE,
                component="text_encoder",
                file_path="/models/text-encoder.gguf",
                config_source="/models/config.json",
            ),
            id="text-encoder",
        ),
        pytest.param(
            "tokenizer",
            TokenizerComponentArtifact(
                source_type=ComponentSourceType.LOCAL_DIR,
                component="tokenizer",
                file_path="/models/tokenizer",
            ),
            id="tokenizer",
        ),
        pytest.param(
            "scheduler",
            SchedulerComponentArtifact(
                source_type=ComponentSourceType.RAW_CONFIG,
                component="scheduler",
                scheduler_class="FlowMatchEulerDiscreteScheduler",
                text_config={"num_train_timesteps": 1000, "shift": 5.0},
            ),
            id="scheduler",
        ),
    ],
)
def test_component_override_subtypes_round_trip_through_yaml(slot: str, override: ComponentArtifact) -> None:
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="pipeline-hash",
        builder_module="test.module",
        builder_class_name="TestParameters",
        build_data={"_component_overrides": {slot: override}},
    )

    serialized = serialize_pipeline_artifact(artifact)
    document = yaml.safe_load(serialized)
    loaded = deserialize_pipeline_artifact(serialized)
    loaded_override = loaded.build_data["_component_overrides"][slot]

    assert document["build_data"]["_component_overrides"][slot]["artifact_type"] == type(override).__name__
    assert type(loaded_override) is type(override)
    assert loaded_override == override


def test_validate_pipeline_recipe_dependencies_reports_unavailable_items(monkeypatch) -> None:
    def cached_revisions(repo_id: str) -> list[tuple[str, str]]:
        if repo_id == "org/base":
            return [(repo_id, "cached-revision")]
        return []

    monkeypatch.setattr(pipeline_recipe, "_list_cached_repo_revisions", cached_revisions)
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        build_data={"base_repo_id": "org/base", "base_revision": "missing-revision"},
        loras={"/missing/style.safetensors": 0.8},
    )
    artifact = _with_runtime_lora(artifact, "/missing/ic-lora.safetensors")

    issues = validate_pipeline_recipe_dependencies(artifact)

    assert issues == [
        "LoRA file is unavailable: /missing/style.safetensors",
        (
            f"Runtime LoRA adapter '{lora_adapter_name('/missing/ic-lora.safetensors')}' "
            "file is unavailable: /missing/ic-lora.safetensors"
        ),
        "Repository revision is unavailable locally: org/base (missing-revision)",
    ]


def test_validate_pipeline_recipe_dependencies_accepts_cached_items(monkeypatch, tmp_path) -> None:
    lora_path = tmp_path / "style.safetensors"
    lora_path.touch()
    monkeypatch.setattr(
        pipeline_recipe,
        "_list_cached_repo_revisions",
        lambda repo_id: [(repo_id, "cached-revision")],
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        build_data={"base_repo_id": "org/base", "base_revision": "cached-revision"},
        loras={str(lora_path): 0.8},
    )

    assert validate_pipeline_recipe_dependencies(artifact) == []


def test_validate_pipeline_recipe_dependencies_checks_base_repo_revision(monkeypatch) -> None:
    monkeypatch.setattr(
        pipeline_recipe,
        "_list_cached_repo_revisions",
        lambda repo_id: [(repo_id, "cached-revision")],
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        build_data={"base_repo_id": "org/base", "revision": "missing-revision"},
    )

    assert validate_pipeline_recipe_dependencies(artifact) == [
        "Repository revision is unavailable locally: org/base (missing-revision)"
    ]


@pytest.mark.parametrize(
    ("scheduler_kwargs", "expected_lines"),
    [
        (
            {"source_type": ComponentSourceType.RAW_CONFIG, "text_config": {"shift": 5.0}},
            ["    Config: Inline"],
        ),
        (
            {"source_type": ComponentSourceType.LOCAL_DIR, "config_source": "/models/scheduler_config.json"},
            ["    Path: /models/scheduler_config.json"],
        ),
        (
            {
                "source_type": ComponentSourceType.HF_REPO,
                "repo_ref": HFRepoRef(repo_id="org/model", revision="commit-hash", subfolder="scheduler"),
            },
            ["    Model: org/model", "    Revision: commit-hash", "    Subfolder: scheduler"],
        ),
    ],
)
def test_loaded_summary_describes_scheduler_override(scheduler_kwargs, expected_lines) -> None:
    scheduler = SchedulerComponentArtifact(
        component="scheduler",
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        **scheduler_kwargs,
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="scheduler-hash",
        build_data={"_component_overrides": {"scheduler": scheduler}, "_all_overrides": True},
    )

    summary = format_pipeline_artifact_summary(deserialize_pipeline_artifact(serialize_pipeline_artifact(artifact)))

    assert "    Class: FlowMatchEulerDiscreteScheduler" in summary.splitlines()
    for line in expected_lines:
        assert line in summary.splitlines()


class _OverridesOnlyPipeline:
    def __init__(self, **components) -> None:
        self.components = components


class _OverridesOnlyBuilder(ModularDiffusionPipelineTypePipelineParameters):
    _pipeline_cls_path = f"{__name__}:_OverridesOnlyPipeline"
    _repo_ids = []

    def add_input_parameters(self) -> None: ...

    def remove_input_parameters(self) -> None: ...

    def get_config_kwargs(self) -> dict: ...

    def validate_before_node_run(self) -> None: ...

    def get_build_data(self) -> dict: ...

    @classmethod
    def _build_pipeline_from_repo(cls, build_data, overrides): ...


def test_overrides_only_pipeline_saves_and_rebuilds_with_builder_class() -> None:
    pytest.importorskip("diffusers", reason="requires Diffusers to materialize the scheduler")

    scheduler = SchedulerComponentArtifact(
        source_type=ComponentSourceType.RAW_CONFIG,
        component="scheduler",
        scheduler_class="FlowMatchEulerDiscreteScheduler",
        text_config={"num_train_timesteps": 1000, "shift": 5.0},
    )
    artifact = DiffusionPipelineArtifact(
        pipeline_name="TestPipeline",
        config_hash="overrides-only-hash",
        builder_module=__name__,
        builder_class_name=_OverridesOnlyBuilder.__name__,
        build_data={"_component_overrides": {"scheduler": scheduler}, "_all_overrides": True},
    )

    loaded = deserialize_pipeline_artifact(serialize_pipeline_artifact(artifact))
    pipe = _OverridesOnlyBuilder.build_pipeline_from_build_data(loaded.build_data)

    assert isinstance(pipe, _OverridesOnlyPipeline)
    assert type(pipe.components["scheduler"]).__name__ == "FlowMatchEulerDiscreteScheduler"
    assert pipe.components["scheduler"].config.shift == 5.0
