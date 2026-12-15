from __future__ import annotations

import pytest

from modular_diffusion_nodes_library.component_loading.pipeline_type_registry import get_loadable_component_class
from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import (
    MODULAR_PIPELINE_TYPE_PROVIDER_MAP,
)

pytest.importorskip(
    "diffusers", reason="Reads real diffusers classes; run `make test/exec` for the execution environment."
)

pytestmark = pytest.mark.usefixtures("ampere_gpu")


def _pipeline_type_classes() -> list[tuple[str, type]]:
    seen: dict[type, str] = {}
    for provider, params_cls in MODULAR_PIPELINE_TYPE_PROVIDER_MAP.items():
        for pipeline_type, pipeline_type_cls in params_cls.get_pipeline_type_dict().items():
            seen.setdefault(pipeline_type_cls, f"{provider}-{pipeline_type}")
    return [(case_id, cls) for cls, case_id in seen.items()]


CASES = _pipeline_type_classes()


@pytest.mark.parametrize(("case_id", "pipeline_type_cls"), CASES, ids=[case_id for case_id, _ in CASES])
def test_declared_load_time_slots_are_loadable_models(case_id: str, pipeline_type_cls: type) -> None:
    if pipeline_type_cls.builds_modular_pipeline():
        assert not pipeline_type_cls.get_load_time_quantizable_slots(), case_id
        return

    pipeline_cls = pipeline_type_cls.pipeline_cls()
    component_slots, _ = pipeline_cls._get_signature_keys(pipeline_cls)
    declared = pipeline_type_cls.get_load_time_quantizable_slots()
    optional_model_slots = {"image_encoder"} & declared
    assert declared - optional_model_slots <= set(component_slots), case_id
    assert not (declared & pipeline_type_cls._unloaded_component_slots), case_id

    for slot in declared:
        if slot not in component_slots:
            assert slot in {"image_encoder"}, f"{case_id}.{slot} is not a pipeline component"
            continue
        component_cls = get_loadable_component_class(pipeline_cls, slot)
        assert hasattr(component_cls, "from_pretrained"), f"{case_id}.{slot}: {component_cls} has no from_pretrained"


@pytest.mark.parametrize(("case_id", "pipeline_type_cls"), CASES, ids=[case_id for case_id, _ in CASES])
def test_pipeline_load_quantization_config_uses_only_declared_existing_slots(
    case_id: str, pipeline_type_cls: type
) -> None:
    if not pipeline_type_cls.get_load_time_quantizable_slots():
        assert not pipeline_type_cls.handles_quantization_at_load("int8"), case_id
        return
    if pipeline_type_cls.builds_modular_pipeline():
        return

    from diffusers import PipelineQuantizationConfig  # type: ignore[reportPrivateImportUsage]

    pipeline_cls = pipeline_type_cls.pipeline_cls()
    build_data = {"_load_time_quantization_mode": "int8"}
    kwargs = pipeline_type_cls._load_time_quantization_kwargs(build_data, {}, pipeline_cls=pipeline_cls)
    assert isinstance(kwargs["quantization_config"], PipelineQuantizationConfig), case_id
    component_slots, _ = pipeline_cls._get_signature_keys(pipeline_cls)
    expected = pipeline_type_cls.get_load_time_quantizable_slots() & set(component_slots)
    if (
        "image_encoder" in pipeline_type_cls.get_load_time_quantizable_slots()
        and "image_encoder" not in component_slots
    ):
        expected.add("image_encoder")
    assert set(kwargs["quantization_config"].quant_mapping) == expected, case_id


@pytest.mark.parametrize("pipeline_type_cls", [cls for _, cls in CASES], ids=[case_id for case_id, _ in CASES])
def test_a_device_map_is_dropped_only_where_quantizing_at_load_replaces_it(pipeline_type_cls: type) -> None:
    if not pipeline_type_cls.requires_device_map():
        pytest.skip("Pipeline does not use a fixed device map")
    assert pipeline_type_cls.uses_device_map(quantization_mode=None)
    if pipeline_type_cls.get_load_time_quantizable_slots():
        assert not pipeline_type_cls.uses_device_map(quantization_mode="int8")
        # Overriding every quantizable slot leaves `from_pretrained` nothing to quantize, so the map stays.
        all_slots = pipeline_type_cls.get_load_time_quantizable_slots()
        assert pipeline_type_cls.uses_device_map(quantization_mode="int8", overridden_slots=all_slots)
        # int4 packs on the GPU, so the device map is kept to spread the pipeline across devices.
        assert pipeline_type_cls.uses_device_map(quantization_mode="int4")
    else:
        assert not pipeline_type_cls.handles_quantization_at_load("int8")
        assert pipeline_type_cls.uses_device_map(quantization_mode="int8")


@pytest.mark.parametrize("pipeline_type_cls", [cls for _, cls in CASES], ids=[case_id for case_id, _ in CASES])
def test_int4_keeps_a_balanced_device_map_where_the_pipeline_needs_one(
    pipeline_type_cls: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch", reason="Reads CUDA availability; run `make test/exec`.")
    if not pipeline_type_cls.get_load_time_quantizable_slots():
        pytest.skip("Pipeline does not quantize at load")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pipeline_cls = pipeline_type_cls.pipeline_cls()

    kwargs = pipeline_type_cls._load_time_quantization_kwargs(
        {"_load_time_quantization_mode": "int4"}, {}, pipeline_cls=pipeline_cls
    )

    if pipeline_type_cls.requires_device_map():
        assert kwargs["device_map"] == "balanced"
    else:
        assert kwargs["device_map"] == "cuda"
