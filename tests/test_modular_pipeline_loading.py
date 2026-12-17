"""The shared steps modular pipeline types load with: locations, overrides, loading and placement."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest


@dataclass
class _OpenedPipeline:
    pipe: Any
    manager: Any
    required: list[str]
    pending: dict[str, Any]


def _open(env: SimpleNamespace, overrides: dict[str, Any], revision: str | None = None) -> _OpenedPipeline:
    """Open the fake pipeline and work out what its workflow "active" still has to load."""
    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import (
        open_modular_pipeline,
        pending_component_locations,
        required_component_names,
    )
    from tests.fake_modular_pipeline import BASE_REPO

    pipe, manager = open_modular_pipeline(env.pipeline_cls, BASE_REPO, revision)
    required = required_component_names(pipe, ("active",))
    pending = pending_component_locations(pipe, required, overrides, base_repo=BASE_REPO, base_revision=revision)
    return _OpenedPipeline(pipe, manager, required, pending)


def test_a_load_covers_only_the_components_of_the_selected_workflows(
    modular_pipeline_environment: SimpleNamespace,
) -> None:
    import torch

    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import (
        add_overrides,
        finish_modular_pipeline,
        load_component,
    )
    from tests.fake_modular_pipeline import BASE_REPO

    transformer = object()
    overrides = {"transformer": transformer}
    opened = _open(modular_pipeline_environment, overrides, revision="selected")
    pipe = opened.pipe
    add_overrides(pipe, modular_pipeline_environment.pipeline_cls, overrides, dtype=torch.bfloat16)
    for name, location in opened.pending.items():
        load_component(pipe, name, location)
    finish_modular_pipeline(
        pipe, opened.manager, opened.required, repo_id=BASE_REPO, device="cpu", memory_reserve_margin="12GB"
    )

    # The transformer is overridden, the scheduler comes from its config and "unused" is in no selected workflow.
    assert list(opened.pending) == ["vae"]
    assert pipe.transformer is transformer
    assert pipe.unused is None
    assert pipe.vae.source == BASE_REPO
    assert pipe.vae.load_kwargs["revision"] == "selected"
    assert pipe.events[-1] == "offload"
    assert pipe._manages_runtime_optimisation is True


def test_component_without_a_repo_path_loads_from_the_base_repo(modular_pipeline_environment: SimpleNamespace) -> None:
    """A component the pipeline's index names no repo for comes from the base repo at the selected revision."""
    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import load_component
    from tests.fake_modular_pipeline import BASE_REPO, FakeComponent, component_spec

    env = modular_pipeline_environment
    env.pipeline = env.make_pipeline(vae=component_spec("vae", pretrained_model_name_or_path=None))
    opened = _open(env, {"transformer": object()}, revision="selected")
    load_component(opened.pipe, "vae", opened.pending["vae"])

    vae = env.pipeline.vae
    assert isinstance(vae, FakeComponent)
    assert vae.source == BASE_REPO
    assert vae.load_kwargs["subfolder"] == "vae"
    assert vae.load_kwargs["revision"] == "selected"


def test_pending_component_keeps_the_variant_of_its_spec(modular_pipeline_environment: SimpleNamespace) -> None:
    from tests.fake_modular_pipeline import component_spec

    env = modular_pipeline_environment
    env.pipeline = env.make_pipeline(vae=component_spec("vae", variant="fp16"))

    assert _open(env, {"transformer": object()}).pending["vae"].variant == "fp16"


@pytest.mark.parametrize("explicit_revision", [None, "replacement"])
def test_component_loaded_from_another_location_takes_nothing_from_its_spec(
    modular_pipeline_environment: SimpleNamespace, explicit_revision: str | None
) -> None:
    """A pipeline type that points a component at another repo passes its revision and variant, even as None."""
    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import (
        ComponentLocation,
        load_component,
    )
    from tests.fake_modular_pipeline import component_spec

    env = modular_pipeline_environment
    env.pipeline = env.make_pipeline(vae=component_spec("vae", revision="original", variant="fp16"))
    opened = _open(env, {"transformer": object()}, revision="selected")
    load_component(opened.pipe, "vae", ComponentLocation(repo="org/other", subfolder="vae", revision=explicit_revision))

    assert env.pipeline.vae.source == "org/other"
    assert env.pipeline.vae.load_kwargs["revision"] == explicit_revision
    assert env.pipeline.vae.load_kwargs["variant"] is None


def test_failed_load_reports_its_cause(modular_pipeline_environment: SimpleNamespace) -> None:
    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import load_component
    from tests.fake_modular_pipeline import component_spec

    class Unloadable:
        @classmethod
        def from_pretrained(cls, source: str, **kwargs: Any) -> Any:
            raise OSError("no such snapshot")

    env = modular_pipeline_environment
    env.pipeline = env.make_pipeline(vae=component_spec("vae", type_hint=Unloadable))
    opened = _open(env, {"transformer": object()})

    with pytest.raises(ValueError, match="no such snapshot"):
        load_component(opened.pipe, "vae", opened.pending["vae"])


def test_missing_required_component_stops_the_load_and_names_the_repository(
    modular_pipeline_environment: SimpleNamespace,
) -> None:
    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import finish_modular_pipeline
    from tests.fake_modular_pipeline import BASE_REPO

    opened = _open(modular_pipeline_environment, {})

    with pytest.raises(ValueError, match=r"from 'org/base'\. Failed because components \['transformer', 'vae'\]"):
        finish_modular_pipeline(
            opened.pipe, opened.manager, opened.required, repo_id=BASE_REPO, device="cpu", memory_reserve_margin="12GB"
        )

    assert opened.pipe.events == []


def test_overrides_materialise_with_the_given_context(
    modular_pipeline_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ComponentSourceType,
        MaterializeContext,
        ModelComponentArtifact,
    )
    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import add_overrides

    vae = object()
    seen: list[tuple[str, Any]] = []

    def materialize(self: Any, **kwargs: Any) -> object:
        seen.append((kwargs["slot"], kwargs["context"]))
        return vae

    monkeypatch.setattr(ModelComponentArtifact, "materialize", materialize)
    context = MaterializeContext(model_types=("test-type",))
    override = ModelComponentArtifact(source_type=ComponentSourceType.LOCAL_DIR, component="vae", file_path="/unused")

    env = modular_pipeline_environment
    opened = _open(env, {"vae": override})
    add_overrides(opened.pipe, env.pipeline_cls, {"vae": override}, dtype=torch.bfloat16, context=context)

    assert seen == [("vae", context)]
    assert env.pipeline.vae is vae


def test_override_loads_in_the_data_type_declared_for_its_component(
    modular_pipeline_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An override loads in the type the pipeline gives that component, as the repository's own would."""
    import torch

    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ComponentSourceType,
        ModelComponentArtifact,
    )
    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import add_overrides

    loaded_as: dict[str, str] = {}

    def materialize(self: Any, **kwargs: Any) -> object:
        loaded_as[kwargs["slot"]] = self.torch_dtype
        return object()

    monkeypatch.setattr(ModelComponentArtifact, "materialize", materialize)
    overrides = {
        name: ModelComponentArtifact(source_type=ComponentSourceType.LOCAL_DIR, component=name, file_path="/unused")
        for name in ("transformer", "vae")
    }

    env = modular_pipeline_environment
    opened = _open(env, overrides)
    add_overrides(opened.pipe, env.pipeline_cls, overrides, dtype=torch.float16, dtypes={"vae": torch.float32})

    assert loaded_as == {"transformer": "float16", "vae": "float32"}


def test_disk_backed_component_is_registered_empty_and_reloads_from_its_resolved_location(
    modular_pipeline_environment: SimpleNamespace,
) -> None:
    import torch

    from modular_diffusion_nodes_library.component_loading.modular_pipeline_loading import (
        finish_modular_pipeline,
        load_component,
        register_disk_backed_component,
    )
    from tests.fake_modular_pipeline import BASE_REPO

    env = modular_pipeline_environment
    recorder = env.disk_backed_offload
    opened = _open(env, {}, revision="selected")
    pipe = opened.pipe
    disk_backed = {"vae": register_disk_backed_component(pipe, "vae", opened.pending["vae"], dtype=torch.bfloat16)}
    load_component(pipe, "transformer", opened.pending["transformer"])
    finish_modular_pipeline(
        pipe,
        opened.manager,
        opened.required,
        repo_id=BASE_REPO,
        device="cpu",
        memory_reserve_margin="12GB",
        disk_backed=disk_backed,
    )

    assert pipe.vae is recorder.empty["vae"]
    assert pipe.events == ["register_components:vae", "register:transformer", "disk_backed_offload"]
    assert recorder.described == {"vae": (BASE_REPO, "vae", "selected", torch.bfloat16)}
    assert recorder.enabled == [{"device": "cpu", "components": {"vae": "reload:vae"}, "memory_reserve_margin": "12GB"}]


H3_SHARED_SLOTS = ["vae", "text_encoder", "tokenizer", "scheduler", "audio_vae", "audio_scheduler"]
# (parameters class, the denoiser its workflow loads, the denoiser it leaves alone, override slot)
H3_BUILD_CASES = [
    *[
        ("MiniMaxH3PipelineParameters", "transformer", "transformer_ref", slot)
        for slot in [None, "transformer", *H3_SHARED_SLOTS]
    ],
    *[
        ("MiniMaxH3Ref2VAPipelineParameters", "transformer_ref", "transformer", slot)
        for slot in [None, "transformer_ref", *H3_SHARED_SLOTS]
    ],
]


def _h3_parameters_class(name: str) -> Any:
    from modular_diffusion_nodes_library.standard_parameters import minimax_h3_parameters, minimax_h3_ref2va_parameters

    if name == "MiniMaxH3Ref2VAPipelineParameters":
        return minimax_h3_ref2va_parameters.MiniMaxH3Ref2VAPipelineParameters
    return getattr(minimax_h3_parameters, name)


def _install_h3_pipeline(
    modular_pipeline_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, params_cls: Any
) -> Any:
    """Give the H3 parameters class a fake pipeline with both denoisers, and return its processor."""
    from modular_diffusion_nodes_library.standard_parameters import minimax_h3_parameters
    from tests.fake_modular_pipeline import FakeModularPipeline, component_spec

    shared = [*H3_SHARED_SLOTS, "processor"]
    modular_pipeline_environment.pipeline = FakeModularPipeline(
        [component_spec(name) for name in [*shared, "transformer", "transformer_ref"]],
        sub_blocks={"shared": shared, "denoise": ["transformer"], "denoise_ref": ["transformer_ref"]},
        workflows={
            "t2va": ["shared", "denoise"],
            "fl2va": ["shared", "denoise"],
            "ref2va": ["shared", "denoise_ref"],
        },
    )
    processor = object()
    monkeypatch.setattr(params_cls, "pipeline_cls", lambda: modular_pipeline_environment.pipeline_cls)
    monkeypatch.setattr(params_cls, "_load_processor", lambda source, revision: processor)
    monkeypatch.setattr(minimax_h3_parameters, "get_best_device", lambda: "cpu")
    return processor


@pytest.mark.parametrize(
    ("class_name", "denoiser", "other_denoiser", "override_slot"),
    H3_BUILD_CASES,
    ids=[f"{denoiser}-override-{slot}" for _, denoiser, _, slot in H3_BUILD_CASES],
)
def test_h3_repository_build_loads_only_missing_workflow_components(
    modular_pipeline_environment: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    class_name: str,
    denoiser: str,
    other_denoiser: str,
    override_slot: str | None,
) -> None:
    import torch

    params_cls = _h3_parameters_class(class_name)
    processor = _install_h3_pipeline(modular_pipeline_environment, monkeypatch, params_cls)
    pipeline = modular_pipeline_environment.pipeline
    recorder = modular_pipeline_environment.disk_backed_offload
    overrides = {}
    if override_slot is not None:
        overrides[override_slot] = object()

    result = params_cls.build_pipeline_from_build_data(
        {**params_cls.build_data("org/base", "selected"), "_component_overrides": overrides}
    )

    assert result is pipeline
    if override_slot is not None:
        # Overrides are registered before anything loads from the repository.
        registered = [event for event in pipeline.events if event.startswith("register:")]
        assert registered[0] == f"register:{override_slot}"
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
    modular_pipeline_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ref2va runs `transformer_ref`, so `transformer` is not one of its components."""
    params_cls = _h3_parameters_class("MiniMaxH3Ref2VAPipelineParameters")
    _install_h3_pipeline(modular_pipeline_environment, monkeypatch, params_cls)

    with pytest.raises(ValueError, match="does not declare them in the selected workflows"):
        params_cls.build_pipeline_from_build_data(
            {**params_cls.build_data("org/base", "selected"), "_component_overrides": {"transformer": object()}}
        )

    assert modular_pipeline_environment.pipeline.events == []


def test_h3_build_rejects_a_disk_backed_component_its_workflow_does_not_use(
    modular_pipeline_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong name must not pass silently: the component would load into RAM like any other."""
    params_cls = _h3_parameters_class("MiniMaxH3PipelineParameters")
    _install_h3_pipeline(modular_pipeline_environment, monkeypatch, params_cls)
    monkeypatch.setattr(params_cls, "_disk_backed_component_names", frozenset({"transformer_ref"}))

    with pytest.raises(ValueError, match="'transformer_ref' is not declared by workflow 'fl2va'"):
        params_cls.build_pipeline_from_build_data(params_cls.build_data("org/base", "selected"))

    assert modular_pipeline_environment.pipeline.events == []


def test_h3_build_materialises_overrides_with_the_base_repository_context(
    modular_pipeline_environment: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
        ComponentSourceType,
        HFRepoRef,
        MaterializeContext,
        ModelComponentArtifact,
    )

    params_cls = _h3_parameters_class("MiniMaxH3PipelineParameters")
    _install_h3_pipeline(modular_pipeline_environment, monkeypatch, params_cls)
    contexts: list[Any] = []

    def materialize(self: Any, **kwargs: Any) -> object:
        contexts.append(kwargs["context"])
        return object()

    monkeypatch.setattr(ModelComponentArtifact, "materialize", materialize)
    override = ModelComponentArtifact(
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
