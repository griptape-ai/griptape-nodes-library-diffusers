"""The shared modular loader's lifecycle: overrides, custom loaders, preflight and sources."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest


def test_overrides_precede_defaults_and_scope_workflows(loader_environment: SimpleNamespace) -> None:
    transformer = object()
    pipe = loader_environment.make_loader(workflows=("active",), device="cpu").from_pretrained(
        "org/base", revision="selected", overrides={"transformer": transformer}
    )

    assert pipe.transformer is transformer
    assert pipe.unused is None
    assert pipe.events == ["register:transformer", "register:vae", "offload"]
    assert pipe.vae.source == "org/base"
    assert pipe.vae.load_kwargs["revision"] == "selected"
    assert pipe._manages_runtime_optimisation is True


def test_custom_loader_runs_before_defaults(loader_environment: SimpleNamespace) -> None:
    pipeline = loader_environment.pipeline
    transformer = object()

    def load_transformer(context: Any) -> object:
        assert context.source == "org/base"
        assert context.revision == "selected"
        pipeline.events.append("custom")
        return transformer

    loader_environment.make_loader(
        workflows=("active",), component_loaders={"transformer": load_transformer}, device="cpu"
    ).from_pretrained("org/base", revision="selected")

    assert pipeline.transformer is transformer
    assert pipeline.events == ["custom", "register:transformer", "register:vae", "offload"]


def test_preflight_precedes_override_materialisation(
    loader_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ComponentSourceType,
        ModelComponentArtifact,
    )

    def reject(context: Any) -> None:
        raise RuntimeError("unsupported backend")

    monkeypatch.setattr(ModelComponentArtifact, "materialize", lambda *args, **kwargs: pytest.fail("weights loaded"))
    loader = loader_environment.make_loader(workflows=("active",), component_validators={"transformer": reject})
    override = ModelComponentArtifact(
        load_id="test-vae", source_type=ComponentSourceType.LOCAL_DIR, component="vae", file_path="/unused"
    )

    with pytest.raises(RuntimeError, match="unsupported backend"):
        loader.from_pretrained("org/base", overrides={"vae": override})

    assert loader_environment.pipeline.events == []


@pytest.mark.parametrize("explicit_revision", [None, "replacement"])
def test_source_replacement_does_not_inherit_the_base_revision(
    loader_environment: SimpleNamespace, explicit_revision: str | None
) -> None:
    from tests.fake_modular_pipeline import component_spec

    pipeline = loader_environment.make_pipeline(vae=component_spec("vae", revision="original"))
    loader_environment.pipeline = pipeline
    loader_environment.make_loader(
        workflows=("active",),
        device="cpu",
        component_options={"vae": {"pretrained_model_name_or_path": "org/other", "revision": explicit_revision}},
    ).from_pretrained("org/base", revision="selected")

    assert pipeline.vae.source == "org/other"
    assert pipeline.vae.load_kwargs["revision"] == explicit_revision


def test_component_without_a_repo_path_loads_from_the_base_repo(loader_environment: SimpleNamespace) -> None:
    """A component the pipeline's index names no repo for comes from the base repo at the selected revision."""
    from tests.fake_modular_pipeline import BASE_REPO, FakeComponent, component_spec

    pipeline = loader_environment.make_pipeline(vae=component_spec("vae", pretrained_model_name_or_path=None))
    loader_environment.pipeline = pipeline
    loader_environment.make_loader(workflows=("active",), device="cpu").from_pretrained(
        BASE_REPO, revision="selected", overrides={"transformer": object()}
    )

    assert isinstance(pipeline.vae, FakeComponent)
    assert pipeline.vae.source == BASE_REPO
    assert pipeline.vae.load_kwargs["subfolder"] == "vae"
    assert pipeline.vae.load_kwargs["revision"] == "selected"


@pytest.mark.parametrize(
    ("vae_options", "expected_variant"),
    [
        ({}, "fp16"),
        ({"pretrained_model_name_or_path": "org/other"}, None),
        ({"pretrained_model_name_or_path": "org/other", "variant": "bf16"}, "bf16"),
    ],
    ids=["unchanged-source", "replaced-source", "replaced-source-explicit-variant"],
)
def test_spec_variant_is_kept_only_while_the_source_is_unchanged(
    loader_environment: SimpleNamespace, vae_options: dict[str, Any], expected_variant: str | None
) -> None:
    from tests.fake_modular_pipeline import BASE_REPO, component_spec

    pipeline = loader_environment.make_pipeline(vae=component_spec("vae", variant="fp16"))
    loader_environment.pipeline = pipeline
    loader_environment.make_loader(
        workflows=("active",), device="cpu", component_options={"vae": vae_options}
    ).from_pretrained(BASE_REPO, overrides={"transformer": object()})

    assert pipeline.vae.load_kwargs["variant"] == expected_variant


def test_failed_load_reports_its_cause(loader_environment: SimpleNamespace) -> None:
    from tests.fake_modular_pipeline import BASE_REPO, component_spec

    class Unloadable:
        @classmethod
        def from_pretrained(cls, source: str, **kwargs: Any) -> Any:
            raise OSError("no such snapshot")

    loader_environment.pipeline = loader_environment.make_pipeline(vae=component_spec("vae", type_hint=Unloadable))
    loader = loader_environment.make_loader(workflows=("active",), device="cpu")

    with pytest.raises(ValueError, match="no such snapshot"):
        loader.from_pretrained(BASE_REPO, overrides={"transformer": object()})


def test_overrides_materialise_with_the_given_context(
    loader_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ComponentSourceType,
        MaterializeContext,
        ModelComponentArtifact,
    )
    from tests.fake_modular_pipeline import BASE_REPO

    vae = object()
    seen: list[tuple[str, Any]] = []

    def materialize(self: Any, **kwargs: Any) -> object:
        seen.append((kwargs["slot"], kwargs["context"]))
        return vae

    monkeypatch.setattr(ModelComponentArtifact, "materialize", materialize)
    context = MaterializeContext(model_types=("test-type",))
    override = ModelComponentArtifact(
        load_id="test-vae", source_type=ComponentSourceType.LOCAL_DIR, component="vae", file_path="/unused"
    )

    loader_environment.make_loader(workflows=("active",), device="cpu").from_pretrained(
        BASE_REPO, overrides={"vae": override}, materialize_context=context
    )

    assert seen == [("vae", context)]
    assert loader_environment.pipeline.vae is vae


def test_override_loads_in_the_data_type_declared_for_its_component(
    loader_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An override loads in the type the pipeline gives that component, as the repository's own would."""
    import torch

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ComponentSourceType,
        ModelComponentArtifact,
    )
    from tests.fake_modular_pipeline import BASE_REPO

    loaded_as: dict[str, str] = {}

    def materialize(self: Any, **kwargs: Any) -> object:
        loaded_as[kwargs["slot"]] = self.torch_dtype
        return object()

    monkeypatch.setattr(ModelComponentArtifact, "materialize", materialize)
    overrides = {
        name: ModelComponentArtifact(
            load_id=f"test-{name}", source_type=ComponentSourceType.LOCAL_DIR, component=name, file_path="/unused"
        )
        for name in ("transformer", "vae")
    }

    loader_environment.make_loader(
        workflows=("active",), device="cpu", dtype=torch.float16, component_options={"vae": {"dtype": torch.float32}}
    ).from_pretrained(BASE_REPO, overrides=overrides)

    assert loaded_as == {"transformer": "float16", "vae": "float32"}


def test_disk_backed_component_is_registered_empty_and_reloads_from_its_resolved_location(
    loader_environment: SimpleNamespace,
) -> None:
    import torch

    from tests.fake_modular_pipeline import BASE_REPO

    pipeline = loader_environment.pipeline
    recorder = loader_environment.disk_backed_offload
    loader_environment.make_loader(
        workflows=("active",), device="cpu", disk_backed_components=frozenset({"vae"})
    ).from_pretrained(BASE_REPO, revision="selected")

    assert pipeline.vae is recorder.empty["vae"]
    assert pipeline.events == ["register_components:vae", "register:transformer", "disk_backed_offload"]
    assert recorder.described == {"vae": (BASE_REPO, "vae", "selected", torch.bfloat16)}
    assert recorder.enabled == [{"device": "cpu", "components": {"vae": "reload:vae"}, "memory_reserve_margin": "12GB"}]


def test_overridden_disk_backed_component_stays_in_ram(loader_environment: SimpleNamespace) -> None:
    from tests.fake_modular_pipeline import BASE_REPO

    pipeline = loader_environment.pipeline
    vae = object()
    loader_environment.make_loader(
        workflows=("active",), device="cpu", disk_backed_components=frozenset({"vae"})
    ).from_pretrained(BASE_REPO, overrides={"vae": vae})

    assert pipeline.vae is vae
    assert pipeline.events == ["register:vae", "register:transformer", "offload"]
    assert loader_environment.disk_backed_offload.described == {}


def test_disk_backed_component_outside_the_selected_workflows_is_rejected(
    loader_environment: SimpleNamespace,
) -> None:
    from tests.fake_modular_pipeline import BASE_REPO

    loader = loader_environment.make_loader(workflows=("active",), disk_backed_components=frozenset({"unused"}))

    with pytest.raises(ValueError, match="not declared by the selected workflows"):
        loader.from_pretrained(BASE_REPO)

    assert loader_environment.pipeline.events == []


H3_SHARED_SLOTS = ["vae", "text_encoder", "tokenizer", "scheduler", "audio_vae", "audio_scheduler"]
# (parameters class, the denoiser its workflow loads, the denoiser it leaves alone, override slot)
H3_BUILD_CASES = [
    *[
        ("MiniMaxH3PipelineParameters", "transformer", "transformer_ref", slot)
        for slot in [None, "transformer", *H3_SHARED_SLOTS]
    ],
    *[
        ("MiniMaxH3Ref2VAPipelineParameters", "transformer_ref", "transformer", slot)
        for slot in [None, *H3_SHARED_SLOTS]
    ],
]


def _h3_parameters_class(name: str) -> Any:
    from modular_diffusion_nodes_library.standard_parameters import minimax_h3_parameters, minimax_h3_ref2va_parameters

    if name == "MiniMaxH3Ref2VAPipelineParameters":
        return minimax_h3_ref2va_parameters.MiniMaxH3Ref2VAPipelineParameters
    return getattr(minimax_h3_parameters, name)


def _install_h3_pipeline(loader_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, params_cls: Any) -> Any:
    """Give the H3 parameters class a fake pipeline with both denoisers, and return its processor."""
    from modular_diffusion_nodes_library.standard_parameters import minimax_h3_parameters
    from tests.fake_modular_pipeline import FakeModularPipeline, component_spec

    shared = [*H3_SHARED_SLOTS, "processor"]
    loader_environment.pipeline = FakeModularPipeline(
        [component_spec(name) for name in [*shared, "transformer", "transformer_ref"]],
        sub_blocks={"shared": shared, "denoise": ["transformer"], "denoise_ref": ["transformer_ref"]},
        workflows={
            "t2va": ["shared", "denoise"],
            "fl2va": ["shared", "denoise"],
            "ref2va": ["shared", "denoise_ref"],
        },
    )
    processor = object()
    monkeypatch.setattr(params_cls, "pipeline_cls", lambda: loader_environment.pipeline_cls)
    monkeypatch.setattr(params_cls, "_load_processor", lambda source, revision: processor)
    monkeypatch.setattr(minimax_h3_parameters, "get_best_device", lambda: "cpu")
    return processor


@pytest.mark.parametrize(
    ("class_name", "denoiser", "other_denoiser", "override_slot"),
    H3_BUILD_CASES,
    ids=[f"{denoiser}-override-{slot}" for _, denoiser, _, slot in H3_BUILD_CASES],
)
def test_h3_repository_build_loads_only_missing_workflow_components(
    loader_environment: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    class_name: str,
    denoiser: str,
    other_denoiser: str,
    override_slot: str | None,
) -> None:
    import torch

    params_cls = _h3_parameters_class(class_name)
    processor = _install_h3_pipeline(loader_environment, monkeypatch, params_cls)
    pipeline = loader_environment.pipeline
    recorder = loader_environment.disk_backed_offload
    overrides = {}
    if override_slot is not None:
        overrides[override_slot] = object()

    result = params_cls.build_pipeline_from_build_data(
        {**params_cls.build_data("org/base", "selected"), "_component_overrides": overrides}
    )

    assert result is pipeline
    assert pipeline.processor is processor
    assert getattr(pipeline, other_denoiser) is None
    for name in dict.fromkeys([denoiser, *params_cls.get_component_slots()]):
        component = getattr(pipeline, name)
        if name in overrides:
            assert component is overrides[name]
        elif name == "text_encoder":
            # Kept on disk: registered empty, to be reloaded from the selected repository and revision.
            assert component is recorder.empty["text_encoder"]
        else:
            assert component.source == "org/base"
            assert component.load_kwargs["revision"] == "selected"
    if "text_encoder" in overrides:
        # An overridden text encoder is held in RAM, so stock offload covers every component.
        assert recorder.described == {}
        assert pipeline.events[-1] == "offload"
    else:
        assert recorder.described == {"text_encoder": ("org/base", "text_encoder", "selected", torch.bfloat16)}
        assert recorder.enabled == [
            {"device": "cpu", "components": {"text_encoder": "reload:text_encoder"}, "memory_reserve_margin": "12GB"}
        ]
        assert pipeline.events[-1] == "disk_backed_offload"


def test_ref2va_build_rejects_a_transformer_override(
    loader_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ref2va runs `transformer_ref`, so `transformer` is not one of its components."""
    params_cls = _h3_parameters_class("MiniMaxH3Ref2VAPipelineParameters")
    _install_h3_pipeline(loader_environment, monkeypatch, params_cls)

    with pytest.raises(ValueError, match="does not declare them in the selected workflows"):
        params_cls.build_pipeline_from_build_data(
            {**params_cls.build_data("org/base", "selected"), "_component_overrides": {"transformer": object()}}
        )

    assert loader_environment.pipeline.events == []


def test_h3_build_materialises_overrides_with_the_base_repository_context(
    loader_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ComponentSourceType,
        HFRepoRef,
        MaterializeContext,
        ModelComponentArtifact,
    )

    params_cls = _h3_parameters_class("MiniMaxH3PipelineParameters")
    _install_h3_pipeline(loader_environment, monkeypatch, params_cls)
    contexts: list[Any] = []

    def materialize(self: Any, **kwargs: Any) -> object:
        contexts.append(kwargs["context"])
        return object()

    monkeypatch.setattr(ModelComponentArtifact, "materialize", materialize)
    override = ModelComponentArtifact(
        load_id="test-h3-transformer",
        source_type=ComponentSourceType.SINGLE_FILE,
        component="transformer",
        file_path="/unused/h3.gguf",
    )

    params_cls.build_pipeline_from_build_data(
        {**params_cls.build_data("org/base", "selected"), "_component_overrides": {"transformer": override}}
    )

    assert contexts == [
        MaterializeContext(
            base_repo=HFRepoRef("org/base", revision="selected"),
            config_repos=("MiniMaxAI/MiniMax-H3",),
            model_types=("minimax-h3",),
        )
    ]
