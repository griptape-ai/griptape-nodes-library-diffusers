from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch", reason="Requires execution dependencies; run `make test/exec`.")
nn = torch.nn
pytest.importorskip("optimum.quanto", reason="Requires execution dependencies; run `make test/exec`.")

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


def test_int4_packed_weights_are_detected() -> None:
    # quanto saves int4 weights a level deeper than int8 and fp8: `weight._data._data`
    assert packed_quant_io._state_has_packed_weights(["fc.weight._data._data", "fc.weight._scale"])  # noqa: SLF001
    assert packed_quant_io._state_has_packed_weights(["fc.weight._data", "fc.weight._scale"])  # noqa: SLF001
    assert not packed_quant_io._state_has_packed_weights(["fc.weight", "fc.bias"])  # noqa: SLF001


def test_int4_packed_keys_align_with_the_quantization_map() -> None:
    state = {"encoder.fc.weight._data._data": torch.ones(1), "encoder.fc.weight._scale": torch.ones(1)}
    qmap = {"fc": {"weights": "qint4"}}

    aligned = packed_quant_io._align_state_dict_to_qmap(state, qmap)  # noqa: SLF001

    assert "fc.weight._data._data" in aligned


@pytest.mark.parametrize("rows", [8, 7])
def test_int4_weights_unpack_without_the_compiled_kernel(rows: int) -> None:
    from optimum.quanto.tensor.packed import PackedTensor

    values = torch.randint(0, 16, (rows, 5), dtype=torch.uint8)
    packed = PackedTensor.pack(values, bits=4)

    with packed_quant_io._unpack_without_compiled_kernel():  # noqa: SLF001
        unpacked = packed.unpack()

    assert torch.equal(unpacked, values)
    assert PackedTensor.unpack is not packed_quant_io._unpack_without_compiled_kernel  # noqa: SLF001
