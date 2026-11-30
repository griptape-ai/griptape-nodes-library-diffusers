from __future__ import annotations

import pickle
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="Uses execution dependencies; run in the execution environment.")
pytest.importorskip("diffusers", reason="Uses execution dependencies; run in the execution environment.")
pytest.importorskip("safetensors", reason="Uses execution dependencies; run in the execution environment.")
pytest.importorskip("accelerate", reason="Uses execution dependencies; run in the execution environment.")
pytest.importorskip("transformers", reason="Uses execution dependencies; run in the execution environment.")

from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import DiffusionPipelineArtifact  # noqa: E402
from modular_diffusion_nodes_library.memory_estimation import pipeline_memory_estimator  # noqa: E402
from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import (  # noqa: E402
    MODULAR_PIPELINE_TYPE_PROVIDER_MAP,
)
from modular_diffusion_nodes_library.tools import estimate_workflow_memory as workflow_memory  # noqa: E402
from modular_diffusion_nodes_library.tools import workflow_extraction  # noqa: E402

LIBRARY_ROOT = Path(__file__).parents[1]

TEST_PIPELINE_NAME = "TestPipeline"
SYNTHETIC_PIPELINE_NAME = "FluxPipeline"
SYNTHETIC_WIDTH = 640
SYNTHETIC_HEIGHT = 480
SYNTHETIC_FRAME_COUNT = 1
TEMPLATE_SIZE = 1024
NON_ALIGNED_WIDTH = 641
NON_ALIGNED_HEIGHT = 479
VIDEO_SOURCE_FRAME_COUNT = 17
IMAGE_LATENT_SHAPE = (1, 16, 60, 80)
VIDEO_LATENT_SHAPE = (1, 16, 5, 60, 80)


def _pickle_expression(value: object) -> str:
    return f"pickle.loads({pickle.dumps(value)!r})"


def _synthetic_workflow() -> str:
    """A pre-0.21 workflow, values pickled: builder, noise node and Generate Latent, wired in a line."""
    request = "await GriptapeNodes.ahandle_request"
    return f"""# schema_version = "0.20.0"
import pickle

async def build_workflow():
    top_level_unique_values_dict = {{
        "provider": {_pickle_expression("Flux")},
        "pipeline_type": {_pickle_expression(SYNTHETIC_PIPELINE_NAME)},
        "model": {_pickle_expression("black-forest-labs/FLUX.1-dev")},
        "width": {_pickle_expression(SYNTHETIC_WIDTH)},
        "height": {_pickle_expression(SYNTHETIC_HEIGHT)},
        "frames": {_pickle_expression(SYNTHETIC_FRAME_COUNT)},
    }}
    builder_name = ({request}(CreateNodeRequest(node_type="LatentDiffusionPipelineBuilderNode"))).node_name
    node_name = ({request}(CreateNodeRequest(node_type="NoiseLatentNode"))).node_name
    generate_name = ({request}(CreateNodeRequest(node_type="DiffusionPipelineGenerateLatentNode"))).node_name
    {request}(CreateConnectionRequest(
        source_node_name=builder_name,
        source_parameter_name="pipeline",
        target_node_name=node_name,
        target_parameter_name="pipeline",
    ))
    {request}(CreateConnectionRequest(
        source_node_name=node_name,
        source_parameter_name="pipeline",
        target_node_name=generate_name,
        target_parameter_name="pipeline",
    ))
    {request}(CreateConnectionRequest(
        source_node_name=node_name,
        source_parameter_name="output_latent",
        target_node_name=generate_name,
        target_parameter_name="input_latent",
    ))
    {request}(SetParameterValueRequest(
        node_name=builder_name,
        parameter_name="provider",
        value=top_level_unique_values_dict["provider"],
    ))
    {request}(SetParameterValueRequest(
        node_name=builder_name,
        parameter_name="pipeline_type",
        value=top_level_unique_values_dict["pipeline_type"],
    ))
    {request}(SetParameterValueRequest(
        node_name=builder_name,
        parameter_name="model",
        value=top_level_unique_values_dict["model"],
    ))
    {request}(SetParameterValueRequest(
        node_name=node_name,
        parameter_name="width",
        value=top_level_unique_values_dict["width"],
    ))
    {request}(SetParameterValueRequest(
        node_name=node_name,
        parameter_name="height",
        value=top_level_unique_values_dict["height"],
    ))
    {request}(SetParameterValueRequest(
        node_name=node_name,
        parameter_name="num_frames",
        value=top_level_unique_values_dict["frames"],
    ))
"""


# Statements for small 0.21-style workflows, where values are plain literals.
BUILDER = "LatentDiffusionPipelineBuilderNode"
NOISE = "NoiseLatentNode"
GENERATE = "DiffusionPipelineGenerateLatentNode"
LORA_ENTRY = "loras_ParameterListUniqueParamID_1"
# A pickle naming a function. Reading it has to fail without calling anything.
UNSAFE_PICKLE = "pickle.loads(b'cos\\nsystem\\n.')"


def _node(name: str, node_type: str, label: str | None = None) -> str:
    label_argument = ""
    if label is not None:
        label_argument = f', node_name="{label}"'
    request = f'CreateNodeRequest(node_type="{node_type}"{label_argument})'
    return f"{name} = (await GriptapeNodes.ahandle_request({request})).node_name"


def _value(node: str, parameter: str, value: object) -> str:
    return _value_expression(node, parameter, repr(value))


def _value_expression(node: str, parameter: str, expression: str) -> str:
    request = f'SetParameterValueRequest(node_name={node}, parameter_name="{parameter}", value={expression})'
    return f"await GriptapeNodes.ahandle_request({request})"


def _connection(source: str, source_parameter: str, target: str, target_parameter: str) -> str:
    request = (
        f'CreateConnectionRequest(source_node_name={source}, source_parameter_name="{source_parameter}", '
        f'target_node_name={target}, target_parameter_name="{target_parameter}")'
    )
    return f"await GriptapeNodes.ahandle_request({request})"


def _flux_builder(name: str) -> list[str]:
    return [
        _node(name, BUILDER),
        _value(name, "provider", "Flux"),
        _value(name, "pipeline_type", "FluxPipeline"),
        _value(name, "model", "black-forest-labs/FLUX.1-dev"),
    ]


def _noise(name: str) -> list[str]:
    return [_node(name, NOISE), _value(name, "width", SYNTHETIC_WIDTH), _value(name, "height", SYNTHETIC_HEIGHT)]


def _generation(noise: str) -> list[str]:
    """A Generate Latent node taking both its pipeline and its latent from `noise`."""
    generate = f"generate_{noise}"
    return [
        _node(generate, GENERATE),
        _connection(noise, "pipeline", generate, "pipeline"),
        _connection(noise, "output_latent", generate, "input_latent"),
    ]


def _extract(tmp_path: Path, *statements: str, table: str = "{}") -> workflow_extraction.WorkflowMemoryInput:
    body = "".join(f"    {statement}\n" for statement in statements)
    source = (
        f'# schema_version = "0.21.0"\nasync def build_workflow():\n    top_level_unique_values_dict = {table}\n{body}'
    )
    path = tmp_path / "workflow.py"
    path.write_text(source, encoding="utf-8")
    return workflow_extraction.extract_workflow(path)


def _runtime_lora_counts(target: workflow_extraction.WorkflowEstimateTarget) -> list[int]:
    return [len(step.metadata["loras"]) for step in target.artifact.runtime_adapter_steps()]


def test_extract_workflow_does_not_execute_workflow(tmp_path: Path) -> None:
    path = tmp_path / "workflow.py"
    path.write_text(_synthetic_workflow(), encoding="utf-8")

    extracted = workflow_memory.extract_workflow(path)

    assert len(extracted.targets) == 1
    target = extracted.targets[0]
    assert target.artifact.pipeline_name == SYNTHETIC_PIPELINE_NAME
    assert target.dimensions.width == SYNTHETIC_WIDTH
    assert target.dimensions.height == SYNTHETIC_HEIGHT
    assert target.dimensions.num_frames == SYNTHETIC_FRAME_COUNT


def test_extract_repository_text_to_image_template() -> None:
    path = LIBRARY_ROOT / "workflows" / "templates" / "Text2Image.py"

    extracted = workflow_memory.extract_workflow(path)

    assert extracted.targets
    assert extracted.targets[0].artifact.pipeline_name == "ZImagePipeline"
    assert extracted.targets[0].dimensions.width == TEMPLATE_SIZE
    assert extracted.targets[0].dimensions.height == TEMPLATE_SIZE
    assert extracted.targets[0].dimensions.num_frames == 41


def _builder_class_for(canonical_name: str) -> type:
    return next(
        parameters_class
        for provider_parameters_class in MODULAR_PIPELINE_TYPE_PROVIDER_MAP.values()
        for parameters_class in provider_parameters_class.get_pipeline_type_dict().values()
        if parameters_class.pipeline_name() == canonical_name
    )


@pytest.mark.parametrize(
    ("canonical_name", "loaded_class_name"),
    [
        ("FluxPipeline", "FluxPipeline"),
        ("StableDiffusionXLPipeline", "StableDiffusionXLImg2ImgPipeline"),
        ("StableDiffusion3Pipeline", "StableDiffusion3Img2ImgPipeline"),
    ],
)
def test_resolve_pipeline_cls_uses_registered_builder_identity(canonical_name: str, loaded_class_name: str) -> None:
    builder_class = _builder_class_for(canonical_name)
    artifact = DiffusionPipelineArtifact(
        pipeline_name=canonical_name,
        builder_module=builder_class.__module__,
        builder_class_name=builder_class.__name__,
    )

    resolved = pipeline_memory_estimator.resolve_pipeline_cls(artifact)

    assert resolved is builder_class.pipeline_cls()
    assert resolved.__name__ == loaded_class_name


def test_resolve_pipeline_cls_rejects_mismatched_pipeline_name() -> None:
    builder_class = _builder_class_for("FluxPipeline")
    artifact = DiffusionPipelineArtifact(
        pipeline_name="ZImagePipeline",
        builder_module=builder_class.__module__,
        builder_class_name=builder_class.__name__,
    )

    with pytest.raises(ValueError, match="registered for 'FluxPipeline'"):
        pipeline_memory_estimator.resolve_pipeline_cls(artifact)


def test_resolve_pipeline_cls_rejects_loaded_class_name_as_identity() -> None:
    builder_class = _builder_class_for("StableDiffusionXLPipeline")
    artifact = DiffusionPipelineArtifact(
        pipeline_name="StableDiffusionXLImg2ImgPipeline",
        builder_module=builder_class.__module__,
        builder_class_name=builder_class.__name__,
    )

    with pytest.raises(ValueError, match="registered for 'StableDiffusionXLPipeline'"):
        pipeline_memory_estimator.resolve_pipeline_cls(artifact)


class _SlotPipeline:
    _optional_components: list[str] = []


def test_weight_bearing_slots_drops_unloaded_component_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pipeline_memory_estimator,
        "_module_component_slots",
        lambda _pipeline_cls: ["text_encoder", "transformer", "transformer_ref", "vae"],
    )

    slots = pipeline_memory_estimator._weight_bearing_slots(  # noqa: SLF001
        _SlotPipeline,
        {},
        all_overrides=False,
        model_index=None,
        unloaded_slots=frozenset({"transformer"}),
    )

    assert slots == ["text_encoder", "transformer_ref", "vae"]


def test_weight_bearing_slots_drops_unloaded_slots_from_all_override_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        pipeline_memory_estimator,
        "_module_component_slots",
        lambda _pipeline_cls: ["transformer", "transformer_ref", "vae"],
    )
    overrides = {"transformer": object(), "transformer_ref": object(), "vae": object()}

    slots = pipeline_memory_estimator._weight_bearing_slots(  # noqa: SLF001
        _SlotPipeline,
        overrides,  # type: ignore[arg-type]
        all_overrides=True,
        model_index=None,
        unloaded_slots=frozenset({"transformer_ref"}),
    )

    assert slots == ["transformer", "vae"]


@pytest.mark.parametrize(
    ("canonical_name", "unloaded_slots"),
    [
        ("MiniMaxH3ModularPipeline", frozenset({"transformer_ref"})),
        ("MiniMaxH3Ref2VAModularPipeline", frozenset({"transformer"})),
        ("FluxPipeline", frozenset()),
    ],
)
def test_builder_declares_the_component_slots_its_workflow_never_loads(
    canonical_name: str, unloaded_slots: frozenset[str]
) -> None:
    builder_class = _builder_class_for(canonical_name)

    assert builder_class.get_unloaded_component_slots() == unloaded_slots


def test_minimax_unloaded_slots_match_the_upstream_workflow_components() -> None:
    """fl2va and ref2va share one upstream class whose specs list both transformers; each
    workflow loads only one, so the other must be declared unloaded."""
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3Blocks

    blocks = MiniMaxH3Blocks()
    all_components = {spec.name for spec in blocks.expected_components}
    for canonical_name in ("MiniMaxH3ModularPipeline", "MiniMaxH3Ref2VAModularPipeline"):
        builder_class = _builder_class_for(canonical_name)
        workflow = builder_class._workflow  # noqa: SLF001
        loaded = {spec.name for spec in blocks.get_workflow(workflow).expected_components}
        unloaded_denoisers = {slot for slot in all_components - loaded if slot.startswith("transformer")}

        assert builder_class.get_unloaded_component_slots() == unloaded_denoisers


def test_untrusted_builder_identity_is_rejected_before_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module_name = f"untrusted_builder_{tmp_path.name.replace('-', '_')}"
    import_marker = tmp_path / "module_imported.txt"
    malicious_module = tmp_path / f"{module_name}.py"
    malicious_module.write_text(
        "from pathlib import Path\n"
        f"Path({str(import_marker)!r}).write_text('imported', encoding='utf-8')\n"
        "class UntrustedBuilder:\n"
        "    @classmethod\n"
        "    def pipeline_cls(cls):\n"
        "        return object\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    artifact = DiffusionPipelineArtifact(
        pipeline_name="FluxPipeline",
        builder_module=module_name,
        builder_class_name="UntrustedBuilder",
        build_data={"base_repo_id": "org/model"},
    )
    dimensions = workflow_extraction.WorkflowDimensionAssignment(
        "noise", SYNTHETIC_WIDTH, SYNTHETIC_HEIGHT, SYNTHETIC_FRAME_COUNT
    )
    workflow = workflow_extraction.WorkflowMemoryInput(
        tmp_path / "workflow.py", [workflow_extraction.WorkflowEstimateTarget(artifact, dimensions)]
    )

    with pytest.raises(ValueError, match="is not registered"):
        workflow_memory.estimate_workflow(workflow)

    assert not import_marker.exists()


def test_value_held_in_the_value_table_is_read(tmp_path: Path) -> None:
    statements = [
        _node("builder", BUILDER),
        _value("builder", "provider", "Flux"),
        _value("builder", "pipeline_type", "FluxPipeline"),
        _value_expression("builder", "model", "decode_value(top_level_unique_values_dict['k'])"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements, table="{'k': 'black-forest-labs/FLUX.1-schnell'}").targets[0].artifact

    assert artifact.build_data["base_repo_id"] == "black-forest-labs/FLUX.1-schnell"


def test_new_workflow_rejects_missing_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "workflow.py"
    path.write_text("async def build_workflow():\n    pass\n", encoding="utf-8")

    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="schema_version"):
        workflow_extraction.extract_workflow(path)


def test_resolve_noise_latent_shape_uses_driver_without_snapping(monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = DiffusionPipelineArtifact(pipeline_name=TEST_PIPELINE_NAME)
    sentinel_pipe = object()

    class FakeDriver:
        def create_noise_latent(self, source_shape, generator_state):  # noqa: ARG002
            return workflow_memory.LatentArtifact(
                shape=IMAGE_LATENT_SHAPE,
                dtype="torch.bfloat16",
                source_shape=source_shape,
            )

    monkeypatch.setattr(workflow_memory, "_build_shape_only_pipe", lambda value: sentinel_pipe)
    monkeypatch.setattr(workflow_memory, "create_driver", lambda pipe, pipeline_name: FakeDriver())

    assert (
        workflow_memory.resolve_noise_latent_shape(
            artifact,
            width=NON_ALIGNED_WIDTH,
            height=NON_ALIGNED_HEIGHT,
        )
        == IMAGE_LATENT_SHAPE
    )


def test_fully_modular_pipeline_is_reported_as_unsupported() -> None:
    builder_class = _builder_class_for("WanAnimate2Pipeline")
    artifact = DiffusionPipelineArtifact(
        pipeline_name="WanAnimate2Pipeline",
        builder_module=builder_class.__module__,
        builder_class_name=builder_class.__name__,
        build_data={"repo_id": "org/wan-animate-2", "revision": "main"},
    )

    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="fully modular pipeline"):
        workflow_memory.resolve_noise_latent_shape(artifact, width=432, height=768, num_frames=81)


def test_latent_shape_for_a_driver_without_a_modular_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    builder_class = _builder_class_for("LTX2Pipeline")
    artifact = DiffusionPipelineArtifact(
        pipeline_name="LTX2Pipeline",
        builder_module=builder_class.__module__,
        builder_class_name=builder_class.__name__,
        build_data={"base_repo_id": "org/ltx2", "revision": "main"},
    )
    # Empty configs build the real VAE and transformer with their class defaults:
    # 64x spatial and 16x temporal compression, 128 latent channels.
    monkeypatch.setattr(workflow_memory, "resolve_base_component_config", lambda repo_id, slot, revision: {})

    shape = workflow_memory.resolve_noise_latent_shape(artifact, width=1536, height=1024, num_frames=121)

    assert shape == (1, 128, 8, 16, 24)


def test_resolved_image_latent_shape_is_separate_from_source_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = DiffusionPipelineArtifact(pipeline_name=TEST_PIPELINE_NAME)
    monkeypatch.setattr(workflow_memory, "resolve_noise_latent_shape", lambda *args, **kwargs: IMAGE_LATENT_SHAPE)

    latent = workflow_memory._make_latent(artifact, NON_ALIGNED_WIDTH, NON_ALIGNED_HEIGHT, None)

    assert latent.shape == IMAGE_LATENT_SHAPE
    assert latent.source_shape == (1, 3, NON_ALIGNED_HEIGHT, NON_ALIGNED_WIDTH)


def test_video_latent_requires_and_preserves_raw_frame_count(monkeypatch: pytest.MonkeyPatch) -> None:
    class VideoDriver:
        produces_video = True

    monkeypatch.setattr(workflow_memory, "get_driver_class", lambda _: VideoDriver)
    monkeypatch.setattr(workflow_memory, "resolve_noise_latent_shape", lambda *args, **kwargs: VIDEO_LATENT_SHAPE)
    artifact = DiffusionPipelineArtifact(pipeline_name="VideoPipeline")

    latent = workflow_memory._make_latent(
        artifact,
        NON_ALIGNED_WIDTH,
        NON_ALIGNED_HEIGHT,
        VIDEO_SOURCE_FRAME_COUNT,
    )

    assert latent.shape == VIDEO_LATENT_SHAPE
    assert latent.source_shape == (1, 3, VIDEO_SOURCE_FRAME_COUNT, NON_ALIGNED_HEIGHT, NON_ALIGNED_WIDTH)


def test_estimate_workflow_json_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "workflow.py"
    path.write_text(_synthetic_workflow(), encoding="utf-8")

    class Estimate:
        def to_dict(self) -> dict[str, object]:
            return {
                "pipeline_name": TEST_PIPELINE_NAME,
                "estimated_peak_gb": 1.0,
                "components": [],
                "warnings": [],
            }

    workflow = workflow_memory.extract_workflow(path)
    received_latents: list[workflow_memory.LatentArtifact] = []

    def fake_estimator(artifact, latent, *, resident_pipe):
        assert artifact is workflow.targets[0].artifact
        assert resident_pipe is None
        received_latents.append(latent)
        return Estimate()

    monkeypatch.setattr(workflow_memory, "resolve_noise_latent_shape", lambda *args, **kwargs: IMAGE_LATENT_SHAPE)
    monkeypatch.setattr(workflow_memory, "estimate_pipeline_memory_from_artifact", fake_estimator)
    monkeypatch.setattr(workflow_memory, "_is_video_artifact", lambda artifact: False)
    result = workflow_memory.estimate_workflow(workflow)

    assert len(received_latents) == 1
    assert received_latents[0].shape == IMAGE_LATENT_SHAPE
    assert received_latents[0].source_shape == (1, 3, SYNTHETIC_HEIGHT, SYNTHETIC_WIDTH)
    assert result["builders"][0]["dimensions"] == {
        "width": SYNTHETIC_WIDTH,
        "height": SYNTHETIC_HEIGHT,
    }
    assert result["builders"][0]["estimate"] == {
        "estimated_peak_gb": 1.0,
        "components": [],
        "warnings": [],
    }


@pytest.mark.parametrize(
    ("table", "reason"),
    [
        ("{'a': top_level_unique_values_dict['a']}", "its entry in the value table is not a literal value"),
        ("{'a': pickle.loads(b'cnot_allowed\\nThing\\n.')}", "its pickle names 'not_allowed.Thing'"),
        ("{}", "its key 'a' is not in the value table"),
    ],
)
def test_value_table_entry_that_cannot_be_read_says_why(tmp_path: Path, table: str, reason: str) -> None:
    statements = [
        _node("builder", BUILDER),
        _value("builder", "provider", "Flux"),
        _value("builder", "pipeline_type", "FluxPipeline"),
        _value_expression("builder", "model", "decode_value(top_level_unique_values_dict['a'])"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(workflow_extraction.WorkflowExtractionError, match=f"its 'model' could not be read: {reason}"):
        _extract(tmp_path, *statements, table=table)


def test_setting_that_cannot_be_read_is_reported_when_it_is_used(tmp_path: Path) -> None:
    statements = [
        _node("builder", BUILDER, label="Build Pipeline"),
        _value("builder", "provider", "Flux"),
        _value("builder", "pipeline_type", "FluxPipeline"),
        _value_expression("builder", "model", UNSAFE_PICKLE),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError,
        match="node 'Build Pipeline'.*its 'model' could not be read: its pickle names 'os.system'",
    ):
        _extract(tmp_path, *statements)


def test_wired_value_that_cannot_be_read_names_the_node_it_comes_from(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("model_text", "TextInput", label="Model Name"),
        _value_expression("model_text", "text", UNSAFE_PICKLE),
        _connection("model_text", "text", "builder", "model"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError,
        match="its 'model' is wired from node 'Model Name', whose value could not be read",
    ):
        _extract(tmp_path, *statements)


def test_value_that_cannot_be_read_is_ignored_when_nothing_uses_it(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("prompt", "TextInput", label="Prompt"),
        _value_expression("prompt", "text", UNSAFE_PICKLE),
        # A second builder that no generation takes its pipeline from.
        _node("spare_builder", BUILDER),
        _value_expression("spare_builder", "provider", UNSAFE_PICKLE),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    extracted = _extract(tmp_path, *statements)

    assert [target.artifact.pipeline_name for target in extracted.targets] == ["FluxPipeline"]


def test_size_that_cannot_be_read_says_why_when_the_flags_are_missing(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("noise", NOISE, label="Create Noise Latent"),
        _value_expression("noise", "width", UNSAFE_PICKLE),
        _value("noise", "height", SYNTHETIC_HEIGHT),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    dimensions = _extract(tmp_path, *statements).targets[0].dimensions

    assert (dimensions.width, dimensions.height) == (None, SYNTHETIC_HEIGHT)
    with pytest.raises(
        workflow_extraction.WorkflowExtractionError,
        match="Supply --width and --height.*'Create Noise Latent': its 'width' could not be read",
    ):
        workflow_memory._resolve_dimensions(dimensions, width=None, height=None, num_frames=None)


def test_target_without_a_pipeline_connection_is_reported(tmp_path: Path) -> None:
    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="'pipeline' input of node 'noise'"):
        _extract(tmp_path, *_flux_builder("builder"), *_noise("noise"), *_generation("noise"))


def test_unsupported_node_on_the_pipeline_path_is_reported(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("other", "SomeOtherNode"),
        *_noise("noise"),
        _connection("builder", "pipeline", "other", "pipeline"),
        _connection("other", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="unsupported type 'SomeOtherNode'"):
        _extract(tmp_path, *statements)


def test_apply_controlnet_without_a_controlnet_is_reported(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("apply_controlnet", "ControlNetDiffusionPipelineBuilderNode"),
        *_noise("noise"),
        _connection("builder", "pipeline", "apply_controlnet", "pipeline"),
        _connection("apply_controlnet", "controlnet_pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="no ControlNet node"):
        _extract(tmp_path, *statements)


def test_saved_values_the_reader_does_not_use_are_never_decoded(tmp_path: Path) -> None:
    unreadable = "pickle.loads(b'cnot_allowed\\nThing\\n.')"
    statements = [
        *_flux_builder("builder"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        _value_expression("builder", "pipeline", unreadable),
        _value_expression("noise", "pipeline", unreadable),
        *_generation("noise"),
    ]

    extracted = _extract(tmp_path, *statements)

    assert [target.artifact.pipeline_name for target in extracted.targets] == ["FluxPipeline"]


def test_runtime_loras_keep_targets_with_the_same_pipeline_and_size_apart(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        *_noise("first_stage"),
        _node("load_lora", "LoadLora"),
        _value("load_lora", "file_path", "/loras/detail.safetensors"),
        _node("activate_lora", "LoraActivationPipelineNode"),
        *_noise("second_stage"),
        _connection("builder", "pipeline", "first_stage", "pipeline"),
        _connection("first_stage", "pipeline", "activate_lora", "pipeline"),
        _connection("load_lora", "loras", "activate_lora", LORA_ENTRY),
        _connection("activate_lora", "lora_pipeline", "second_stage", "pipeline"),
        *_generation("first_stage"),
        *_generation("second_stage"),
    ]

    extracted = _extract(tmp_path, *statements)

    counts_by_node = {target.dimensions.node_name: _runtime_lora_counts(target) for target in extracted.targets}
    assert counts_by_node == {"first_stage": [], "second_stage": [1]}


def _lora_weights(target: workflow_extraction.WorkflowEstimateTarget) -> list[dict[str, float]]:
    return [
        {path: lora["weight"] for path, lora in step.metadata["loras"].items()}
        for step in target.artifact.runtime_adapter_steps()
    ]


def test_connected_lora_entry_reads_the_load_lora_node_not_saved_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GRIPTAPE_WORKSPACE_DIR", str(tmp_path))
    statements = [
        *_flux_builder("builder"),
        _node("load_lora", "LoadLora"),
        _value("load_lora", "file_path", "{workspace_dir}/loras/detail.safetensors"),
        _value("load_lora", "weight", 0.5),
        _node("activate_lora", "LoraActivationPipelineNode"),
        # Both saved values below record an earlier run: a different weight, and a LoRA since disconnected.
        _value("activate_lora", LORA_ENTRY, {"path": "{workspace_dir}/loras/detail.safetensors", "weight": 1.0}),
        _value("activate_lora", "loras", [{"path": "/loras/disconnected.safetensors", "weight": 1.0}]),
        *_noise("noise"),
        _connection("builder", "pipeline", "activate_lora", "pipeline"),
        _connection("load_lora", "loras", "activate_lora", LORA_ENTRY),
        _connection("activate_lora", "lora_pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    extracted = _extract(tmp_path, *statements)

    assert [_lora_weights(target) for target in extracted.targets] == [
        [{str(tmp_path / "loras" / "detail.safetensors"): 0.5}]
    ]


def test_lora_entry_with_a_saved_value_but_no_connection_is_reported(tmp_path: Path) -> None:
    statements = [
        _node("builder", BUILDER, label="Build Pipeline"),
        _value("builder", "provider", "Flux"),
        _value("builder", "pipeline_type", "FluxPipeline"),
        _value("builder", "model", "black-forest-labs/FLUX.1-dev"),
        _value("builder", LORA_ENTRY, {"path": "/loras/style.safetensors", "weight": 0.8}),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError,
        match=f"node 'Build Pipeline'.*LoRA entry '{LORA_ENTRY}' has a saved value but nothing is connected to it",
    ):
        _extract(tmp_path, *statements)


@pytest.mark.parametrize("empty_entry", [[], {}])
def test_empty_lora_entry_without_a_connection_is_ignored(tmp_path: Path, empty_entry: object) -> None:
    statements = [
        *_flux_builder("builder"),
        _value("builder", LORA_ENTRY, empty_entry),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert artifact.loras == {}


def test_lora_from_a_node_the_reader_cannot_read_is_reported(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("lora_picker", "SomeDictNode", label="LoRA Picker"),
        *_noise("noise"),
        _connection("lora_picker", "value", "builder", LORA_ENTRY),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError, match="from node 'LoRA Picker' of type 'SomeDictNode'"
    ):
        _extract(tmp_path, *statements)


def test_quantized_override_marks_the_pipeline_prequantized(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("load_transformer", "LoadComponent"),
        _value("load_transformer", "component", "Transformer"),
        _value("load_transformer", "source_type", "Single File"),
        _value("load_transformer", "file_path", "/models/flux1-dev-Q4.gguf"),
        *_noise("noise"),
        _connection("load_transformer", "component_output", "builder", "component_transformer"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert artifact.is_prequantized is True
    assert artifact.supports_layerwise_casting is False


@pytest.mark.parametrize(
    ("cached", "expected_revision"),
    [
        ([("black-forest-labs/FLUX.1-dev", "cached-snapshot")], "cached-snapshot"),
        ([], "main"),
    ],
)
def test_builder_model_resolves_to_the_locally_cached_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cached: list[tuple[str, str]], expected_revision: str
) -> None:
    monkeypatch.setattr(workflow_extraction, "list_repo_revisions_in_cache", lambda repo_id: cached)
    statements = [
        *_flux_builder("builder"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert artifact.build_data == {"base_repo_id": "black-forest-labs/FLUX.1-dev", "base_revision": expected_revision}


def test_scheduler_loaded_from_a_local_path_is_an_override(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("load_scheduler", "LoadSchedulerComponent"),
        _value("load_scheduler", "scheduler_class", "FlowMatchEulerDiscreteScheduler"),
        _value("load_scheduler", "source_type", "Local Path"),
        _value("load_scheduler", "config_path", "/models/scheduler"),
        *_noise("noise"),
        _connection("load_scheduler", "component_output", "builder", "component_scheduler"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert sorted(artifact.build_data["_component_overrides"]) == ["scheduler"]


def test_apply_controlnet_on_a_controlnet_pipeline_is_reported(tmp_path: Path) -> None:
    controlnet_model = "Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0"
    statements = [
        *_flux_builder("builder"),
        _node("first_controlnet", "ControlNetNode"),
        _value("first_controlnet", "controlnet_model", controlnet_model),
        _node("second_controlnet", "ControlNetNode"),
        _value("second_controlnet", "controlnet_model", controlnet_model),
        _node("first_apply", "ControlNetDiffusionPipelineBuilderNode"),
        _node("second_apply", "ControlNetDiffusionPipelineBuilderNode", label="Apply ControlNet 2"),
        *_noise("noise"),
        _connection("builder", "pipeline", "first_apply", "pipeline"),
        _connection("first_controlnet", "control_net", "first_apply", "control_nets_ParameterListUniqueParamID_1"),
        _connection("first_apply", "controlnet_pipeline", "second_apply", "pipeline"),
        _connection("second_controlnet", "control_net", "second_apply", "control_nets_ParameterListUniqueParamID_2"),
        _connection("second_apply", "controlnet_pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError, match="'Apply ControlNet 2'.*already has ControlNets"
    ):
        _extract(tmp_path, *statements)


@pytest.mark.parametrize(
    ("builder_values", "message"),
    [
        ({"provider": "Flux", "pipeline_type": "FluxPipeline"}, "no model is selected"),
        ({"provider": "Flux", "pipeline_type": "FluxFillPipeline"}, "no model is selected"),
        ({"provider": "Nope", "pipeline_type": "Nope", "model": "org/model"}, "not supported"),
    ],
)
def test_builder_errors_name_the_node_and_the_workflow(
    tmp_path: Path, builder_values: dict[str, str], message: str
) -> None:
    statements = [
        _node("builder", BUILDER, label="Build Pipeline"),
        *[_value("builder", name, value) for name, value in builder_values.items()],
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(workflow_extraction.WorkflowExtractionError) as error:
        _extract(tmp_path, *statements)

    assert f"pipeline builder 'Build Pipeline' in workflow '{tmp_path / 'workflow.py'}'" in str(error.value)
    assert message in str(error.value)


def test_estimate_pipeline_memory_node_is_a_target(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        *_noise("noise"),
        _node("estimate", "PipelineMemoryEstimateNode"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        _connection("noise", "pipeline", "estimate", "pipeline"),
        _connection("noise", "output_latent", "estimate", "latent"),
    ]

    extracted = _extract(tmp_path, *statements)

    assert [(target.artifact.pipeline_name, target.dimensions.node_name) for target in extracted.targets] == [
        ("FluxPipeline", "noise")
    ]


def test_generation_runs_the_pipeline_wired_into_it(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("noise_builder"),
        _node("generate_builder", BUILDER),
        _value("generate_builder", "provider", "Flux"),
        _value("generate_builder", "pipeline_type", "FluxPipeline"),
        _value("generate_builder", "model", "black-forest-labs/FLUX.1-schnell"),
        *_noise("noise"),
        _node("generate", GENERATE),
        _connection("noise_builder", "pipeline", "noise", "pipeline"),
        _connection("generate_builder", "pipeline", "generate", "pipeline"),
        _connection("noise", "output_latent", "generate", "input_latent"),
    ]

    extracted = _extract(tmp_path, *statements)

    assert [target.artifact.build_data["base_repo_id"] for target in extracted.targets] == [
        "black-forest-labs/FLUX.1-schnell"
    ]
    assert [target.dimensions.node_name for target in extracted.targets] == ["noise"]


def test_latent_is_traced_through_earlier_generations_and_reroutes(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        *_noise("noise"),
        *_generation("noise"),
        _node("pipeline_dot", "DotNode"),
        _node("latent_dot", "DotNode"),
        _node("refine", GENERATE),
        _connection("builder", "pipeline", "noise", "pipeline"),
        _connection("generate_noise", "pipeline", "pipeline_dot", "value"),
        _connection("generate_noise", "output_latent", "latent_dot", "value"),
        _connection("pipeline_dot", "value", "refine", "pipeline"),
        _connection("latent_dot", "value", "refine", "input_latent"),
    ]

    extracted = _extract(tmp_path, *statements)

    # Both generations run the same pipeline at the same size, so they are one estimate.
    assert [target.dimensions.node_name for target in extracted.targets] == ["noise"]
    assert extracted.warnings == []


def test_generation_from_an_encoded_latent_is_skipped_with_a_warning(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        *_noise("noise"),
        *_generation("noise"),
        _node("encode", "VaeEncodeNode", label="Encode Media"),
        _node("image_to_image", GENERATE, label="Image To Image"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        _connection("builder", "pipeline", "encode", "pipeline"),
        _connection("encode", "pipeline", "image_to_image", "pipeline"),
        _connection("encode", "latent_tensor", "image_to_image", "input_latent"),
    ]

    extracted = _extract(tmp_path, *statements)

    assert [target.dimensions.node_name for target in extracted.targets] == ["noise"]
    assert len(extracted.warnings) == 1
    assert extracted.warnings[0].startswith(
        "Skipped node 'Image To Image': its latent comes from node 'Encode Media' of type 'VaeEncodeNode'"
    )


def test_wired_size_is_read_from_the_integer_input_node_not_the_saved_value(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        # The noise node saved 640 x 480 on its last run; the Integer Input nodes now hold 1920 x 1080.
        *_noise("noise"),
        _node("width", "IntegerInput"),
        _value("width", "integer", 1920),
        _node("width_dot", "DotNode"),
        _node("height", "IntegerInput"),
        _value("height", "integer", 1080),
        _connection("width", "integer", "width_dot", "value"),
        _connection("width_dot", "value", "noise", "width"),
        _connection("height", "integer", "noise", "height"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    dimensions = _extract(tmp_path, *statements).targets[0].dimensions

    assert (dimensions.width, dimensions.height, dimensions.missing_reason) == (1920, 1080, None)


def test_size_wired_from_start_flow_must_come_from_the_command_line(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        *_noise("noise"),
        _node("start", "StartFlow", label="Start Flow"),
        _connection("start", "width", "noise", "width"),
        _connection("start", "height", "noise", "height"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    dimensions = _extract(tmp_path, *statements).targets[0].dimensions

    assert (dimensions.width, dimensions.height) == (None, None)
    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="Supply --width and --height.*'Start Flow'"):
        workflow_memory._resolve_dimensions(dimensions, width=None, height=None, num_frames=None)
    assert workflow_memory._resolve_dimensions(dimensions, width=768, height=1344, num_frames=None) == (768, 1344, None)


def test_builder_setting_wired_from_start_flow_is_reported(tmp_path: Path) -> None:
    statements = [
        _node("builder", BUILDER, label="Build Pipeline"),
        _value("builder", "provider", "Flux"),
        _value("builder", "pipeline_type", "FluxPipeline"),
        _value("builder", "model", "black-forest-labs/FLUX.1-dev"),
        _node("start", "StartFlow", label="Start Flow"),
        _connection("start", "pipeline_type", "builder", "pipeline_type"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError,
        match="'Build Pipeline'.*'pipeline_type' is wired from node 'Start Flow' of type 'StartFlow'",
    ):
        _extract(tmp_path, *statements)


def test_model_wired_from_a_text_input_is_read_from_it(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("model_text", "TextInput"),
        _value("model_text", "text", "black-forest-labs/FLUX.1-schnell"),
        _connection("model_text", "text", "builder", "model"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert artifact.build_data["base_repo_id"] == "black-forest-labs/FLUX.1-schnell"


def test_flux_fill_builder_uses_the_model_from_the_workflow(tmp_path: Path) -> None:
    statements = [
        _node("builder", BUILDER),
        _value("builder", "provider", "Flux"),
        _value("builder", "pipeline_type", "FluxFillPipeline"),
        _value("builder", "model", "example-org/FLUX.1-Fill-finetune"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert artifact.pipeline_name == "FluxFillPipeline"
    assert artifact.build_data["base_repo_id"] == "example-org/FLUX.1-Fill-finetune"


def test_override_through_a_reroute_is_applied(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("load_transformer", "LoadComponent"),
        _value("load_transformer", "component", "Transformer"),
        _value("load_transformer", "source_type", "Single File"),
        _value("load_transformer", "file_path", "/models/flux1-dev-Q4.gguf"),
        _node("dot", "DotNode"),
        _connection("load_transformer", "component_output", "dot", "value"),
        _connection("dot", "value", "builder", "component_transformer"),
        *_noise("noise"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert sorted(artifact.build_data["_component_overrides"]) == ["transformer"]


def test_controlnet_from_another_node_type_is_reported(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("picker", "SomeOtherNode", label="ControlNet Picker"),
        _node("apply_controlnet", "ControlNetDiffusionPipelineBuilderNode"),
        *_noise("noise"),
        _connection("builder", "pipeline", "apply_controlnet", "pipeline"),
        _connection("picker", "value", "apply_controlnet", "control_nets_ParameterListUniqueParamID_1"),
        _connection("apply_controlnet", "controlnet_pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError, match="node 'ControlNet Picker'.*not a Load ControlNet"
    ):
        _extract(tmp_path, *statements)


def test_latent_connections_that_loop_are_reported(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        _node("first", GENERATE, label="First Pass"),
        _node("second", GENERATE, label="Second Pass"),
        _connection("second", "output_latent", "first", "input_latent"),
        _connection("first", "output_latent", "second", "input_latent"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError, match="latent connections loop back to node 'First Pass'"
    ):
        _extract(tmp_path, *statements)


def test_pipeline_connections_that_loop_are_reported(tmp_path: Path) -> None:
    statements = [
        *_noise("noise"),
        _node("first_reroute", "DotNode", label="Reroute A"),
        _node("second_reroute", "DotNode", label="Reroute B"),
        _connection("second_reroute", "value", "first_reroute", "value"),
        _connection("first_reroute", "value", "second_reroute", "value"),
        _node("generate", GENERATE),
        _connection("noise", "output_latent", "generate", "input_latent"),
        _connection("first_reroute", "value", "generate", "pipeline"),
    ]

    with pytest.raises(
        workflow_extraction.WorkflowExtractionError, match="pipeline connections loop back to node 'Reroute A'"
    ):
        _extract(tmp_path, *statements)


def test_setting_wires_that_loop_are_reported(tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        *_noise("noise"),
        _node("first_number", "IntegerInput", label="Width A"),
        _node("second_number", "IntegerInput", label="Width B"),
        _connection("second_number", "integer", "first_number", "integer"),
        _connection("first_number", "integer", "second_number", "integer"),
        _connection("first_number", "integer", "noise", "width"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    with pytest.raises(workflow_extraction.WorkflowExtractionError, match="wires loop back to node 'Width A'"):
        _extract(tmp_path, *statements)


def test_incomplete_load_component_gives_no_override(tmp_path: Path) -> None:
    # Pins what the command does today: the component is left out and the base model's is estimated.
    # Run for real, this workflow fails Load Component's validation because no file is set.
    statements = [
        *_flux_builder("builder"),
        _node("load_transformer", "LoadComponent"),
        _value("load_transformer", "component", "Transformer"),
        _value("load_transformer", "source_type", "Single File"),
        *_noise("noise"),
        _connection("load_transformer", "component_output", "builder", "component_transformer"),
        _connection("builder", "pipeline", "noise", "pipeline"),
        *_generation("noise"),
    ]

    artifact = _extract(tmp_path, *statements).targets[0].artifact

    assert "_component_overrides" not in artifact.build_data


def test_size_flags_apply_to_every_generation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    statements = [
        *_flux_builder("builder"),
        *_noise("small"),
        _node("large", NOISE),
        _value("large", "width", 1536),
        _value("large", "height", 1024),
        _connection("builder", "pipeline", "small", "pipeline"),
        _connection("builder", "pipeline", "large", "pipeline"),
        *_generation("small"),
        *_generation("large"),
    ]
    workflow = _extract(tmp_path, *statements)

    class Estimate:
        def to_dict(self) -> dict[str, object]:
            return {}

    monkeypatch.setattr(workflow_memory, "resolve_noise_latent_shape", lambda *args, **kwargs: IMAGE_LATENT_SHAPE)
    monkeypatch.setattr(workflow_memory, "estimate_pipeline_memory_from_artifact", lambda *args, **kwargs: Estimate())
    monkeypatch.setattr(workflow_memory, "_is_video_artifact", lambda artifact: False)

    from_workflow = workflow_memory.estimate_workflow(workflow)
    from_flags = workflow_memory.estimate_workflow(workflow, width=768, height=768)

    assert [entry["dimensions"] for entry in from_workflow["builders"]] == [
        {"width": SYNTHETIC_WIDTH, "height": SYNTHETIC_HEIGHT},
        {"width": 1536, "height": 1024},
    ]
    assert [entry["dimensions"] for entry in from_flags["builders"]] == [
        {"width": 768, "height": 768},
        {"width": 768, "height": 768},
    ]
