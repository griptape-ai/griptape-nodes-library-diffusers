from griptape_nodes.exe_types.core_types import Parameter, ParameterMode
from griptape_nodes.exe_types.node_types import BaseNode


class LoraParameters:
    def __init__(self, node: BaseNode):
        self._node = node

    def add_input_parameters(self) -> None:
        self._node.add_parameter(
            Parameter(
                name="weight",
                default_value=1.0,
                input_types=["float"],
                type="float",
                tooltip="Weight applied to the LoRA. Higher values amplify the LoRA's effect; 0.0 disables it.",
                ui_options={"slider": {"min_val": 0.0, "max_val": 1.0}, "step": 0.01},
            )
        )

    def add_output_parameters(self) -> None:
        self._node.add_parameter(
            Parameter(
                name="output_lora",
                default_value={},
                type="loras",
                output_type="loras",
                allowed_modes={ParameterMode.OUTPUT},
                tooltip="Mapping of LoRA file paths to weights. Connect this output to the Build Pipeline node's `loras` input.",
            )
        )

    def get_weight(self) -> float:
        return float(self._node.get_parameter_value("weight"))

    def set_output_lora(self, lora: dict) -> None:
        self._node.set_parameter_value("output_lora", lora)
        self._node.parameter_output_values["output_lora"] = lora
