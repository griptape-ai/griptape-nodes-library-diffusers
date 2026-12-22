"""`quantization_mode` is applied while an LTX2 pipeline loads, so no component is held at full size first.

diffusers quantizes each component as it is read and skips one passed in as an override, so a component override
is quantized here as it is built, unless its weights are already quantized (a GGUF transformer).
"""

from __future__ import annotations

from typing import Any

import pytest
from griptape_nodes.exe_types.param_components.huggingface.huggingface_model_parameter import HuggingFaceModelParameter

from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
    ComponentSourceType,
    HFRepoRef,
    MaterializeContext,
    ModelComponentArtifact,
)
from modular_diffusion_nodes_library.component_loading.load_time_quantization import (
    LOAD_TIME_QUANTIZATION_MODES,
    Int4ScaleSearch,
    QuantizationOptions,
    load_time_device_map,
    load_time_quantization_config,
)
from modular_diffusion_nodes_library.nodes.latent_diffusion_pipeline_builder_node import (
    LatentDiffusionPipelineBuilderNode,
)
from modular_diffusion_nodes_library.parameters.modular_pipeline_type_parameters import (
    ModularDiffusionPipelineTypePipelineParameters,
)
from modular_diffusion_nodes_library.standard_parameters.flux2_klein_parameters import Flux2KleinPipelineParameters
from modular_diffusion_nodes_library.standard_parameters.flux2_parameters import Flux2PipelineParameters
from modular_diffusion_nodes_library.standard_parameters.ltx2_parameters import LTX2PipelineParameters

MODES = sorted(LOAD_TIME_QUANTIZATION_MODES)
PREQUANTIZED_FLUX2_REPO = "diffusers/FLUX.2-dev-bnb-4bit"
HQQ_OPTIONS = QuantizationOptions(int4_scale_search=Int4ScaleSearch.HQQ)

pytestmark = pytest.mark.usefixtures("ampere_gpu")


def test_every_quantization_mode_is_handled_at_load() -> None:
    assert MODES == ["fp8", "int4", "int8"]
    for mode in MODES:
        assert LTX2PipelineParameters.handles_quantization_at_load(mode)
    assert not LTX2PipelineParameters.handles_quantization_at_load("None")


@pytest.fixture
def uncached_models_resolve(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve any selected model to a fixed revision, so a test needs no model in the local cache."""

    def get_repo_revision(self: HuggingFaceModelParameter) -> tuple[str, str]:
        repo_id, _ = self._key_to_repo_revision(self._node.get_parameter_value(self._parameter_name))  # noqa: SLF001
        return repo_id, "test-revision"

    monkeypatch.setattr(
        HuggingFaceModelParameter, "list_repo_revisions", lambda self: [(PREQUANTIZED_FLUX2_REPO, "test-revision")]
    )
    monkeypatch.setattr(HuggingFaceModelParameter, "get_repo_revision", get_repo_revision)


@pytest.mark.usefixtures("uncached_models_resolve")
def test_prequantized_pipeline_never_uses_load_time_quantization() -> None:
    node = LatentDiffusionPipelineBuilderNode(name="builder")
    node.set_parameter_value("provider", "Flux2")
    node.set_parameter_value("memory_optimization_strategy", "Manual")
    node.set_parameter_value("quantization_mode", "int8")

    artifact = node.build_pipeline_artifact()
    assert artifact is not None
    assert "_load_time_quantization_mode" not in artifact.build_data
    assert artifact.is_prequantized


def test_a_pipeline_type_without_declared_slots_is_never_quantized_at_load() -> None:
    for mode in MODES:
        assert not ModularDiffusionPipelineTypePipelineParameters.handles_quantization_at_load(mode)


def _ltx2_builder(*, quantization_mode: str, memory_optimization_strategy: str) -> LatentDiffusionPipelineBuilderNode:
    node = LatentDiffusionPipelineBuilderNode(name="builder")
    node.set_parameter_value("provider", "LTX2")
    node.set_parameter_value("memory_optimization_strategy", memory_optimization_strategy)
    node.set_parameter_value("quantization_mode", quantization_mode)
    return node


@pytest.mark.parametrize("mode", MODES)
def test_manual_quantization_is_done_at_load_and_the_rest_after_build(mode: str) -> None:
    artifact = _ltx2_builder(quantization_mode=mode, memory_optimization_strategy="Manual").build_pipeline_artifact()

    assert artifact is not None
    assert artifact.build_data["_load_time_quantization_mode"] == mode
    assert not artifact.is_prequantized
    step = artifact._optimize_step(is_reuse=False)  # noqa: SLF001
    assert step._optimization_kwargs["quantization_mode"] == mode  # noqa: SLF001
    # Components already quantized at load are recognised by the post-load pass, not listed for it to skip.
    assert step._skip_quantization_components == []  # noqa: SLF001
    assert not artifact.supports_layerwise_casting


@pytest.mark.usefixtures("uncached_models_resolve")
def test_quantization_at_load_is_not_enabled_for_prequantized_flux2_repo() -> None:
    node = LatentDiffusionPipelineBuilderNode(name="builder")
    node.set_parameter_value("provider", "Flux2")
    node.set_parameter_value("memory_optimization_strategy", "Manual")
    node.set_parameter_value("quantization_mode", "int8")
    node.params.pipeline_type_parameters.pipeline_type_pipeline_params.is_prequantized = lambda: True

    artifact = node.build_pipeline_artifact()
    assert artifact is not None
    assert "_load_time_quantization_mode" not in artifact.build_data


@pytest.mark.parametrize(("mode", "strategy"), [("None", "Manual"), *[(mode, "Automatic") for mode in MODES]])
def test_nothing_is_quantized_at_load_without_a_manual_mode(mode: str, strategy: str) -> None:
    artifact = _ltx2_builder(quantization_mode=mode, memory_optimization_strategy=strategy).build_pipeline_artifact()

    assert artifact is not None
    assert "_load_time_quantization_mode" not in artifact.build_data
    assert not artifact.is_prequantized
    assert artifact.supports_layerwise_casting


def _kwargs(build_data: dict, overrides: dict) -> dict:
    pytest.importorskip("diffusers", reason="Builds a real PipelineQuantizationConfig; run `make test/exec`.")
    pipeline_cls = LTX2PipelineParameters.pipeline_cls()
    return LTX2PipelineParameters._load_time_quantization_kwargs(  # noqa: SLF001
        build_data, overrides, pipeline_cls=pipeline_cls
    )


def test_no_quantization_requested_adds_no_kwargs() -> None:
    assert _kwargs({}, {}) == {}


@pytest.mark.parametrize("mode", MODES)
def test_each_slot_gets_the_config_of_its_own_library(mode: str) -> None:
    quant_mapping = _kwargs({"_load_time_quantization_mode": mode}, {})["quantization_config"].quant_mapping

    assert sorted(quant_mapping) == ["connectors", "duration_head", "prompt_enhancer", "text_encoder", "transformer"]
    assert type(quant_mapping["text_encoder"]).__module__.startswith("transformers")
    assert type(quant_mapping["transformer"]).__module__.startswith("diffusers")
    assert type(quant_mapping["connectors"]).__module__.startswith("diffusers")


def test_an_overridden_slot_is_not_quantized_by_the_pipeline() -> None:
    quant_mapping = _kwargs({"_load_time_quantization_mode": "int4"}, {"transformer": object()})[
        "quantization_config"
    ].quant_mapping

    assert sorted(quant_mapping) == ["connectors", "duration_head", "prompt_enhancer", "text_encoder"]


def test_an_empty_slot_list_must_not_become_quantize_everything() -> None:
    all_overridden = dict.fromkeys(
        ("transformer", "text_encoder", "connectors", "duration_head", "prompt_enhancer"), object()
    )

    assert _kwargs({"_load_time_quantization_mode": "int4"}, all_overridden) == {}


@pytest.mark.parametrize("mode", MODES)
def test_lm_head_is_left_unquantized_in_both_libraries(mode: str) -> None:
    """A text encoder that ties `lm_head` to its embeddings compares the two weights while it loads (FLUX.2 dev's
    Mistral3 does), and an int4 `lm_head` cannot be compared, so the load failed."""
    pytest.importorskip("torchao", reason="Builds real quantization configs; run `make test/exec`.")
    pytest.importorskip("diffusers", reason="Builds real quantization configs; run `make test/exec`.")
    from diffusers.models.modeling_utils import ModelMixin
    from transformers import PreTrainedModel

    assert "lm_head" in load_time_quantization_config(mode, PreTrainedModel).modules_to_not_convert
    assert "lm_head" in load_time_quantization_config(mode, ModelMixin).modules_to_not_convert


@pytest.mark.parametrize("mode", MODES)
def test_each_mode_builds_a_config_for_both_libraries(mode: str) -> None:
    pytest.importorskip("torchao", reason="Builds real quantization configs; run `make test/exec`.")
    pytest.importorskip("diffusers", reason="Builds real quantization configs; run `make test/exec`.")
    from diffusers.models.modeling_utils import ModelMixin
    from transformers import PreTrainedModel

    transformers_config = load_time_quantization_config(mode, PreTrainedModel)
    diffusers_config = load_time_quantization_config(mode, ModelMixin)

    expected = {"fp8": "Float8WeightOnlyConfig", "int8": "Int8WeightOnlyConfig", "int4": "Int4WeightOnlyConfig"}[mode]
    assert type(transformers_config).__module__.startswith("transformers")
    assert type(diffusers_config).__module__.startswith("diffusers")
    assert type(transformers_config.quant_type).__name__ == expected
    assert type(diffusers_config.quant_type).__name__ == expected


@pytest.mark.parametrize(("options", "expected"), [(None, "TINYGEMM"), (HQQ_OPTIONS, "HQQ")])
def test_int4_picks_its_scales_as_the_options_say(options: QuantizationOptions | None, expected: str) -> None:
    pytest.importorskip("torchao", reason="Builds real quantization configs; run `make test/exec`.")
    pytest.importorskip("diffusers", reason="Builds real quantization configs; run `make test/exec`.")
    from diffusers.models.modeling_utils import ModelMixin
    from transformers import PreTrainedModel

    for component_cls in (PreTrainedModel, ModelMixin):
        quant_type = load_time_quantization_config("int4", component_cls, options).quant_type
        assert quant_type.int4_choose_qparams_algorithm.name == expected


def test_flux2_dev_int4_searches_for_scales_and_other_pipelines_keep_the_default() -> None:
    """FLUX.2 [dev]'s weights are small enough that the default scale clamp left a blank, artifacted image."""
    assert Flux2PipelineParameters.get_quantization_options() == HQQ_OPTIONS
    assert Flux2KleinPipelineParameters.get_quantization_options() == QuantizationOptions()
    assert LTX2PipelineParameters.get_quantization_options() == QuantizationOptions()


def test_an_unsupported_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="quantization_mode='int2'"):
        load_time_quantization_config("int2", object)


def test_declared_slots_are_pipeline_components() -> None:
    pytest.importorskip("diffusers", reason="Reads the real pipeline signature; run `make test/exec`.")

    pipeline_cls = LTX2PipelineParameters.pipeline_cls()
    components, _ = pipeline_cls._get_signature_keys(pipeline_cls)  # noqa: SLF001  # type: ignore[reportAttributeAccessIssue]

    assert LTX2PipelineParameters._load_time_quantizable_slots <= set(components)  # noqa: SLF001
    assert LTX2PipelineParameters.get_load_time_quantizable_slots() == {
        "connectors",
        "duration_head",
        "prompt_enhancer",
        "text_encoder",
        "transformer",
    }


class _FakeComponent:
    """Stands in for a diffusers model: records how `from_pretrained` was called."""

    calls: list[dict[str, Any]]  # noqa: RUF012

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> str:
        cls.calls.append({"args": args, **kwargs})
        return "built"


class _FakePipeline:
    @classmethod
    def _get_signature_types(cls) -> dict[str, tuple[type, ...]]:
        return {"transformer": (_FakeComponent,), "vae": (_FakeComponent,)}


def _hf_override(slot: str) -> ModelComponentArtifact:
    return ModelComponentArtifact(
        source_type=ComponentSourceType.HF_REPO,
        component=slot,
        repo_ref=HFRepoRef(repo_id="org/model", revision="abc", subfolder=slot),
    )


@pytest.fixture
def fake_component() -> type[_FakeComponent]:
    pytest.importorskip("torch", reason="The loader reads a torch dtype; run `make test/exec`.")
    pytest.importorskip("diffusers", reason="Builds a real quantization config; run `make test/exec`.")
    _FakeComponent.calls = []
    return _FakeComponent


def test_a_repo_override_in_a_quantizable_slot_is_quantized_as_it_loads(fake_component: type[_FakeComponent]) -> None:
    context = MaterializeContext(quantization_mode="int4", quantizable_slots=frozenset({"transformer"}))

    _hf_override("transformer").materialize(pipeline_cls=_FakePipeline, slot="transformer", context=context)

    assert type(fake_component.calls[0]["quantization_config"].quant_type).__name__ == "Int4WeightOnlyConfig"


def test_a_repo_override_is_quantized_with_the_pipeline_types_options(fake_component: type[_FakeComponent]) -> None:
    pytest.importorskip("torchao", reason="Builds a real quantization config; run `make test/exec`.")
    context = MaterializeContext(
        quantization_mode="int4", quantizable_slots=frozenset({"transformer"}), quantization_options=HQQ_OPTIONS
    )

    _hf_override("transformer").materialize(pipeline_cls=_FakePipeline, slot="transformer", context=context)

    quant_type = fake_component.calls[0]["quantization_config"].quant_type
    assert quant_type.int4_choose_qparams_algorithm.name == "HQQ"


def test_an_override_outside_the_quantizable_slots_is_loaded_as_it_is(fake_component: type[_FakeComponent]) -> None:
    context = MaterializeContext(quantization_mode="int4", quantizable_slots=frozenset({"transformer"}))

    _hf_override("vae").materialize(pipeline_cls=_FakePipeline, slot="vae", context=context)

    assert "quantization_config" not in fake_component.calls[0]


def test_no_mode_loads_an_override_as_it_is(fake_component: type[_FakeComponent]) -> None:
    context = MaterializeContext(quantizable_slots=frozenset({"transformer"}))

    _hf_override("transformer").materialize(pipeline_cls=_FakePipeline, slot="transformer", context=context)

    assert "quantization_config" not in fake_component.calls[0]


def test_a_local_folder_override_is_quantized_as_it_loads(fake_component: type[_FakeComponent], tmp_path: Any) -> None:
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    override = ModelComponentArtifact(
        source_type=ComponentSourceType.LOCAL_DIR, component="transformer", file_path=str(tmp_path)
    )
    context = MaterializeContext(quantization_mode="int8", quantizable_slots=frozenset({"transformer"}))

    override.materialize(pipeline_cls=_FakePipeline, slot="transformer", context=context)

    assert type(fake_component.calls[0]["quantization_config"].quant_type).__name__ == "Int8WeightOnlyConfig"


def test_a_quantized_override_is_never_quantized_again() -> None:
    gguf = ModelComponentArtifact(
        source_type=ComponentSourceType.SINGLE_FILE, component="transformer", file_path="/models/unet.gguf"
    )
    context = MaterializeContext(quantization_mode="int4", quantizable_slots=frozenset({"transformer"}))

    assert gguf._load_time_quantization_kwargs(context, "transformer", object) == {}  # noqa: SLF001


def test_quantize_loaded_component_quantizes_linears_and_attaches_a_saveable_quantizer() -> None:
    pytest.importorskip("torchao", reason="Quantizes with torchao; run `make test/exec`.")
    import torch
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.models.modeling_utils import ModelMixin

    from modular_diffusion_nodes_library.component_loading.load_time_quantization import quantize_loaded_component

    class Tiny(ModelMixin, ConfigMixin):
        @register_to_config
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = torch.nn.Linear(128, 128, dtype=torch.bfloat16)
            self.proj_out = torch.nn.Linear(128, 128, dtype=torch.bfloat16)
            self.conv = torch.nn.Conv2d(4, 4, 1, dtype=torch.bfloat16)

    model = Tiny()
    quantize_loaded_component(model, "int8")

    assert type(model.proj_in.weight).__name__ == "Int8Tensor"
    assert type(model.proj_out.weight).__name__ == "Parameter"
    assert type(model.conv.weight).__name__ == "Parameter"
    assert "torchao" in type(model.hf_quantizer).__name__.lower()
    assert model.hf_quantizer.is_serializable


@pytest.mark.parametrize("mode", ["fp8", "int8"])
def test_modes_other_than_int4_load_without_a_device_map(mode: str) -> None:
    assert load_time_device_map(mode) is None


def test_int4_loads_onto_the_gpu_where_its_kernel_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch", reason="Reads CUDA availability; run `make test/exec`.")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    assert load_time_device_map("int4") == "cuda"


def test_int4_without_a_gpu_is_refused_with_a_way_out(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch", reason="Reads CUDA availability; run `make test/exec`.")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match=r"int4 quantization runs on a CUDA GPU.*Try int8 or fp8"):
        load_time_device_map("int4")


def test_quantize_loaded_component_leaves_a_parameterless_component_alone() -> None:
    pytest.importorskip("torchao", reason="Quantizes with torchao; run `make test/exec`.")
    import torch

    from modular_diffusion_nodes_library.component_loading.load_time_quantization import quantize_loaded_component

    component = torch.nn.Module()
    quantize_loaded_component(component, "int8")

    assert not hasattr(component, "hf_quantizer")


def test_quantize_loaded_component_skips_one_that_is_already_quantized() -> None:
    pytest.importorskip("torchao", reason="Quantizes with torchao; run `make test/exec`.")
    import torch
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.models.modeling_utils import ModelMixin

    from modular_diffusion_nodes_library.component_loading.load_time_quantization import quantize_loaded_component

    class Tiny(ModelMixin, ConfigMixin):
        @register_to_config
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = torch.nn.Linear(128, 128, dtype=torch.bfloat16)

    component = Tiny()
    quantize_loaded_component(component, "int8")
    quantized_weight = component.proj_in.weight

    quantize_loaded_component(component, "int8")

    assert component.proj_in.weight is quantized_weight


def test_quantize_loaded_component_quantizes_one_a_load_attached_a_quantizer_to_but_left_unquantized() -> None:
    pytest.importorskip("torchao", reason="Quantizes with torchao; run `make test/exec`.")
    import torch
    from diffusers.configuration_utils import ConfigMixin, register_to_config
    from diffusers.models.modeling_utils import ModelMixin

    from modular_diffusion_nodes_library.component_loading.load_time_quantization import quantize_loaded_component

    class Tiny(ModelMixin, ConfigMixin):
        @register_to_config
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = torch.nn.Linear(128, 128, dtype=torch.bfloat16)

    # A `balanced` device map leaves a component too big for the GPU on the CPU, and the torchao quantizer skips
    # the weights of a component it offloads while still attaching itself.
    component: Any = Tiny()
    component.hf_quantizer = object()
    assert type(component.proj_in.weight).__name__ == "Parameter"

    quantize_loaded_component(component, "int8")

    assert type(component.proj_in.weight).__name__ == "Int8Tensor"


@pytest.mark.parametrize(("quantization_mode", "expected"), [("int4", HQQ_OPTIONS), ("None", None)])
def test_the_after_load_pass_gets_the_builders_options(
    quantization_mode: str, expected: QuantizationOptions | None
) -> None:
    """A slot quantized after it loads (one the pipeline type does not quantize at load) is tuned the same way."""
    from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import DiffusionPipelineArtifact

    artifact = DiffusionPipelineArtifact(
        pipeline_name=Flux2PipelineParameters.pipeline_name(),
        builder_module=Flux2PipelineParameters.__module__,
        builder_class_name=Flux2PipelineParameters.__name__,
        optimization_kwargs={"quantization_mode": quantization_mode},
    )

    step = artifact._optimize_step(is_reuse=False)  # noqa: SLF001

    assert step._quantization_options == expected  # noqa: SLF001
