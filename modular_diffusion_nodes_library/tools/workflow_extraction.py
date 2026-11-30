"""Extract memory-estimation inputs from workflow source without executing it.

The reader rebuilds each pipeline from the workflow graph: the pipeline builder's settings and the
connections between nodes. It does not use the pipeline values saved on nodes, which record the last
run and can be stale. Every Generate Latent and Estimate Pipeline Memory node is an estimate target.
Its pipeline is found by walking its own `pipeline` input upstream to a builder, through Apply
ControlNet and Apply Runtime LoRA nodes. Its size comes from the Create Noise Latent or Create Empty
Latent node its latent input starts from. Both value encodings are read: pickled values (schema
before 0.21) and plain literals wrapped in `decode_value` (0.21 and later).
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import pickle
import re
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any, Literal

from griptape_nodes.exe_types.param_components.huggingface.huggingface_utils import list_repo_revisions_in_cache

from modular_diffusion_nodes_library.artifact_utils.component_artifact import (
    ComponentSourceType,
    HFRepoRef,
    ModelComponentArtifact,
)
from modular_diffusion_nodes_library.artifact_utils.pipeline_artifact import (
    BasePipelineIdentity,
    ControlNetDiffusionPipelineArtifact,
    DiffusionPipelineArtifact,
)
from modular_diffusion_nodes_library.artifact_utils.scheduler_component_artifact import SchedulerComponentArtifact
from modular_diffusion_nodes_library.artifact_utils.text_encoder_component_artifact import TextEncoderComponentArtifact
from modular_diffusion_nodes_library.artifact_utils.tokenizer_component_artifact import TokenizerComponentArtifact
from modular_diffusion_nodes_library.component_loading.component_slots import SLOT_DISPLAY_NAMES
from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import MODULAR_PIPELINE_TYPE_PROVIDER_MAP
from modular_diffusion_nodes_library.parameters.providers import Provider
from modular_diffusion_nodes_library.utils.lora_apply_utils import LoraPipelineRuntimeAdapterStep
from modular_diffusion_nodes_library.utils.lora_spec import LoraSpec

_ALLOWED_GLOBALS = {
    "modular_diffusion_nodes_library.artifact_utils.pipeline_artifact": {
        "DiffusionPipelineArtifact": DiffusionPipelineArtifact,
        "ControlNetDiffusionPipelineArtifact": ControlNetDiffusionPipelineArtifact,
    },
    "modular_diffusion_nodes_library.artifact_utils.component_artifact": {
        "ModelComponentArtifact": ModelComponentArtifact,
        "ComponentSourceType": ComponentSourceType,
        "HFRepoRef": HFRepoRef,
    },
    "modular_diffusion_nodes_library.artifact_utils.text_encoder_component_artifact": {
        "TextEncoderComponentArtifact": TextEncoderComponentArtifact,
    },
    "modular_diffusion_nodes_library.artifact_utils.tokenizer_component_artifact": {
        "TokenizerComponentArtifact": TokenizerComponentArtifact,
    },
    "modular_diffusion_nodes_library.artifact_utils.scheduler_component_artifact": {
        "SchedulerComponentArtifact": SchedulerComponentArtifact,
    },
    "modular_diffusion_nodes_library.utils.lora_apply_utils": {
        "LoraPipelineRuntimeAdapterStep": LoraPipelineRuntimeAdapterStep,
    },
    "modular_diffusion_nodes_library.utils.lora_spec": {
        "LoraSpec": LoraSpec,
    },
    "enum": {"Enum": Enum, "StrEnum": StrEnum},
}

# Nodes that output a value typed on them, and the parameter holding it. A setting wired from one of
# these is read from it; a setting wired from any other node is only known when the workflow runs.
VALUE_NODE_PARAMETERS = {"IntegerInput": "integer", "FloatInput": "float", "BoolInput": "bool", "TextInput": "text"}

# Parameter values the reader decodes, per node type. Everything else is skipped, so a saved output
# the restricted unpickler rejects (a pipeline, an image, a ControlNet artifact) cannot block an estimate.
_READ_PARAMETERS: dict[str, frozenset[str]] = {
    "LatentDiffusionPipelineBuilderNode": frozenset(
        {
            "provider",
            "pipeline_type",
            "model",
            "memory_optimization_strategy",
            "attention_slicing",
            "vae_slicing",
            "vae_tiling",
            "transformer_layerwise_casting",
            "cpu_offload_strategy",
            "quantization_mode",
        }
    ),
    "NoiseLatentNode": frozenset({"width", "height", "num_frames"}),
    "EmptyLatentNode": frozenset({"width", "height", "num_frames"}),
    "LoadComponent": frozenset(
        {"component", "source_type", "file_path", "config_source", "folder_path", "repo_id", "revision", "subfolder"}
    ),
    "LoadSchedulerComponent": frozenset(
        {"scheduler_class", "source_type", "text_config", "config_path", "repo_id", "revision", "subfolder"}
    ),
    "ControlNetNode": frozenset({"controlnet_model"}),
    "LoadLora": frozenset({"file_path", "weight", "trigger_phrase"}),
    **{node_type: frozenset({parameter}) for node_type, parameter in VALUE_NODE_PARAMETERS.items()},
}
# Each entry of the `loras` list on these nodes is its own parameter, named with this prefix.
LORA_LIST_NODE_TYPES = frozenset({"LatentDiffusionPipelineBuilderNode", "LoraActivationPipelineNode"})
LORA_ENTRY_PREFIX = "loras_ParameterListUniqueParamID_"
DIMENSION_PARAMETER_NAMES = frozenset({"width", "height", "num_frames"})
COMPONENT_ARTIFACT_TYPES: dict[str, type] = {
    "ModelComponentArtifact": ModelComponentArtifact,
    "TextEncoderComponentArtifact": TextEncoderComponentArtifact,
    "TokenizerComponentArtifact": TokenizerComponentArtifact,
    "SchedulerComponentArtifact": SchedulerComponentArtifact,
}

PIPELINE_BUILDER_NODE_TYPE = "LatentDiffusionPipelineBuilderNode"
CONTROLNET_BUILDER_NODE_TYPE = "ControlNetDiffusionPipelineBuilderNode"
LORA_ACTIVATION_NODE_TYPE = "LoraActivationPipelineNode"
NOISE_NODE_TYPES = frozenset({"NoiseLatentNode", "EmptyLatentNode"})
GENERATE_NODE_TYPE = "DiffusionPipelineGenerateLatentNode"
REROUTE_NODE_TYPE = "DotNode"
# Estimate targets, the nodes that run a pipeline on a latent, and the name of their latent input.
TARGET_LATENT_INPUTS = {
    GENERATE_NODE_TYPE: "input_latent",
    "PipelineMemoryEstimateNode": "latent",
}
# Nodes that hand a pipeline on unchanged, and the input it comes in on.
PIPELINE_PASS_THROUGH_INPUTS = {
    **dict.fromkeys(
        [
            *NOISE_NODE_TYPES,
            GENERATE_NODE_TYPE,
            "VaeDecodeNode",
            "VaeEncodeNode",
            "VaeMaskEncodeNode",
            "PipelineMemoryEstimateNode",
        ],
        "pipeline",
    ),
    REROUTE_NODE_TYPE: "value",
}
# Nodes whose output latent is the same size as their input latent, and that input.
LATENT_PASS_THROUGH_INPUTS = {GENERATE_NODE_TYPE: "input_latent", REROUTE_NODE_TYPE: "value"}
PIPELINE_NODE_TYPES = frozenset(
    {
        "LatentDiffusionPipelineBuilderNode",
        "NoiseLatentNode",
        "EmptyLatentNode",
        "DiffusionPipelineGenerateLatentNode",
        "PipelineMemoryEstimateNode",
    }
)


class WorkflowExtractionError(ValueError):
    """Raised when a workflow source does not contain supported static data."""


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        module_globals = _ALLOWED_GLOBALS.get(module)
        if module_globals is None or name not in module_globals:
            msg = f"Unsupported pickle global '{module}.{name}' in workflow source."
            raise WorkflowExtractionError(msg)
        return module_globals[name]


def _restricted_loads(payload: bytes) -> Any:
    try:
        return _RestrictedUnpickler(io.BytesIO(payload)).load()
    except WorkflowExtractionError:
        raise
    except (EOFError, pickle.PickleError, ValueError, TypeError, ImportError, AttributeError) as error:
        msg = f"Could not decode a workflow pickle payload: {error}"
        raise WorkflowExtractionError(msg) from error


def _literal_pickle_bytes(node: ast.AST) -> bytes | None:
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr != "loads" or len(node.args) != 1:
        return None
    if not isinstance(node.func.value, ast.Name) or node.func.value.id != "pickle":
        return None
    payload = node.args[0]
    if not isinstance(payload, ast.Constant) or not isinstance(payload.value, bytes):
        return None
    return payload.value


def _keyword_value(call: ast.Call, name: str) -> ast.AST | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _string_or_name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return node.id
    return None


def _request_name(request: ast.Call) -> str | None:
    if isinstance(request.func, ast.Name):
        return request.func.id
    if isinstance(request.func, ast.Attribute):
        return request.func.attr
    return None


def _node_type_from_create_call(call: ast.Call) -> str | None:
    return _string_or_name(_keyword_value(call, "node_type"))


def _create_node_request(statement: ast.Assign) -> ast.Call | None:
    request_result: ast.AST = statement.value
    if isinstance(request_result, ast.Attribute) and request_result.attr == "node_name":
        request_result = request_result.value
    if not isinstance(request_result, ast.Await):
        return None
    call = request_result.value
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
        return None
    if call.func.attr != "ahandle_request" or len(call.args) != 1:
        return None
    request = call.args[0]
    if not isinstance(request, ast.Call):
        return None
    return request


def _node_from_create_assignment(statement: ast.Assign) -> tuple[str, str, str | None] | None:
    request = _create_node_request(statement)
    if request is None:
        return None
    node_type = _node_type_from_create_call(request)
    node_metadata = _keyword_value(request, "node_metadata")
    if node_type is None and isinstance(node_metadata, ast.Dict):
        for key_node, value_node in zip(node_metadata.keys, node_metadata.values, strict=True):
            if (
                isinstance(key_node, ast.Constant)
                and key_node.value == "node_type"
                and isinstance(value_node, ast.Constant)
                and isinstance(value_node.value, str)
            ):
                node_type = value_node.value
                break
    targets = [target.id for target in statement.targets if isinstance(target, ast.Name)]
    if node_type is None or len(targets) != 1:
        return None
    label_node = _keyword_value(request, "node_name")
    label = label_node.value if isinstance(label_node, ast.Constant) and isinstance(label_node.value, str) else None
    return targets[0], node_type, label


@dataclass(frozen=True)
class WorkflowDimensionAssignment:
    node_name: str
    width: int | None
    height: int | None
    num_frames: int | None
    # Why a missing size is missing, for the message asking for --width, --height or --num-frames.
    missing_reason: str | None = None


@dataclass(frozen=True)
class WorkflowBuilder:
    """One pipeline and raw-dimension estimate target extracted from a workflow."""

    artifact: DiffusionPipelineArtifact
    dimensions: WorkflowDimensionAssignment


@dataclass(frozen=True)
class WorkflowMemoryInput:
    """All source-only inputs needed to perform one memory estimate."""

    workflow_path: Path
    builders: list[WorkflowBuilder]
    warnings: list[str] = field(default_factory=list)


class _LatentSizeUnknownError(Exception):
    """The latent reaching an estimate target only gets its size when the workflow runs."""


@dataclass(frozen=True)
class _RunTimeValue:
    """A setting wired from a node whose value only exists when the workflow runs, such as Start Flow."""

    source_label: str
    source_type: str


def _integer_value(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def extract_workflow(path: Path) -> WorkflowMemoryInput:
    """Extract memory-estimation inputs from workflow source without executing it."""
    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, UnicodeError) as error:
        msg = f"Attempted to read workflow '{path}'. Failed because {error}."
        raise WorkflowExtractionError(msg) from error

    _require_schema_version(source)
    graph = _read_graph(path, tree)

    builders: list[WorkflowBuilder] = []
    warnings: list[str] = []
    for node_name, node_type in graph.node_types.items():
        # Find the port to trace for latent dimensions, e.g. Generate Latent's "input_latent".
        latent_input = TARGET_LATENT_INPUTS.get(node_type)
        if latent_input is None:
            continue
        try:
            noise_node = _noise_node_feeding(graph, node_name, latent_input)
        except _LatentSizeUnknownError as reason:
            warnings.append(f"Skipped node {graph.label(node_name)}: {reason}.")
            continue
        artifact = _chain_artifact(graph, _pipeline_chain(graph, node_name))
        builders.append(WorkflowBuilder(artifact, _dimensions(graph, noise_node)))

    if not builders:
        msg = " ".join(
            [
                f"Attempted to find an estimate target in workflow '{path}'. Failed because no Generate Latent",
                "or Estimate Pipeline Memory node gets its latent from a Create Noise Latent or Create Empty",
                "Latent node.",
                *warnings,
            ]
        )
        raise WorkflowExtractionError(msg)
    return WorkflowMemoryInput(path, _deduplicate_builders(builders), warnings)


_SCHEMA_VERSION_PATTERN = re.compile(r'^# schema_version = "([0-9]+(?:\.[0-9]+){1,2})"$', re.MULTILINE)


def _require_schema_version(source: str) -> None:
    if _SCHEMA_VERSION_PATTERN.search(source) is None:
        raise WorkflowExtractionError("Workflow metadata is missing a valid schema_version.")


@dataclass(frozen=True)
class _Connection:
    source_node: str
    source_parameter: str
    target_node: str
    target_parameter: str


@dataclass(frozen=True)
class _WorkflowGraph:
    """What the workflow source states: its nodes, the settings read from them, and their connections."""

    # Source file named in errors, e.g. Path("workflows/templates/Text2Image.py").
    path: Path

    # Node kinds used to recognize estimate targets, e.g. {"node0_name": "NoiseLatentNode"}.
    node_types: dict[str, str]

    # Editor names used in messages, e.g. {"node0_name": "Create Noise Latents"}.
    node_labels: dict[str, str]

    # Decoded inputs used to read dimensions and model settings, e.g. {"node0_name": {"width": 1024}}.
    parameter_values: dict[str, dict[str, Any]]

    # Wires followed upstream, e.g. node18_name.pipeline -> node0_name.pipeline.
    connections: list[_Connection]

    def label(self, node_name: str) -> str:
        """The node's name as the editor shows it, falling back to its name in the workflow source."""
        return f"'{self.node_labels.get(node_name, node_name)}'"

    def incoming(self, node_name: str, parameter_name: str) -> _Connection | None:
        for connection in self.connections:
            if connection.target_node == node_name and connection.target_parameter == parameter_name:
                return connection
        return None


def _read_graph(path: Path, tree: ast.Module) -> _WorkflowGraph:
    node_types, node_labels = _collect_nodes(tree)
    saved_values = _read_parameter_values(path, tree, node_types, node_labels, _literal_value_table(tree))
    graph = _WorkflowGraph(path, node_types, node_labels, saved_values, _read_connections(tree))
    return _WorkflowGraph(path, node_types, node_labels, _wired_settings(graph), graph.connections)


def _wired_settings(graph: _WorkflowGraph) -> dict[str, dict[str, Any]]:
    """Replace the saved value of every wired setting with the value its wire delivers.

    A saved value on a wired input only records the last run. LoRA list entries are left alone:
    `_loras_feeding` reads those from their Load LoRA nodes.
    """
    settings = {node_name: dict(values) for node_name, values in graph.parameter_values.items()}
    for connection in graph.connections:
        node_type = graph.node_types.get(connection.target_node, "")
        parameter_name = connection.target_parameter
        if parameter_name.startswith(LORA_ENTRY_PREFIX) or not _is_read_parameter(node_type, parameter_name):
            continue
        value = _wired_value(graph, connection, visited={connection.target_node})
        node_settings = settings.setdefault(connection.target_node, {})
        if value is None:
            node_settings.pop(parameter_name, None)
        else:
            node_settings[parameter_name] = value
    return settings


def _wired_value(graph: _WorkflowGraph, connection: _Connection, visited: set[str]) -> Any:
    """Follow reroutes and value nodes to a saved value, or mark the source as runtime-only."""
    connection = _through_reroutes(graph, connection)
    source = connection.source_node
    if source in visited:
        msg = (
            f"Attempted to read the settings wired into node {graph.label(connection.target_node)} in workflow "
            f"'{graph.path}'. Failed because the wires loop back to node {graph.label(source)}."
        )
        raise WorkflowExtractionError(msg)
    source_type = graph.node_types.get(source, "")
    value_parameter = VALUE_NODE_PARAMETERS.get(source_type)
    if value_parameter is None or connection.source_parameter != value_parameter:
        return _RunTimeValue(graph.node_labels.get(source, source), source_type)
    upstream = graph.incoming(source, value_parameter)
    if upstream is not None:
        return _wired_value(graph, upstream, visited | {source})
    return graph.parameter_values.get(source, {}).get(value_parameter)


def _through_reroutes(graph: _WorkflowGraph, connection: _Connection) -> _Connection:
    """Return the connection that feeds `connection` once reroute dots on the way are skipped."""
    visited: set[str] = set()
    while graph.node_types.get(connection.source_node) == REROUTE_NODE_TYPE:
        reroute = connection.source_node
        upstream = graph.incoming(reroute, "value")
        if upstream is None or reroute in visited:
            msg = (
                f"Attempted to follow the wire into node {graph.label(connection.target_node)} in workflow "
                f"'{graph.path}'. Failed because reroute node {graph.label(reroute)} on the way has no input."
            )
            raise WorkflowExtractionError(msg)
        visited.add(reroute)
        connection = upstream
    return connection


def _static_settings(graph: _WorkflowGraph, node_name: str) -> dict[str, Any]:
    """Return settings known before execution, including values resolved from wires.

    Raise if any setting is only known when the workflow runs.
    """
    values = graph.parameter_values.get(node_name, {})
    for name, value in values.items():
        if isinstance(value, _RunTimeValue):
            msg = (
                f"Attempted to read node {graph.label(node_name)} in workflow '{graph.path}'. Failed because its "
                f"'{name}' is wired from node '{value.source_label}' of type '{value.source_type}', whose value "
                "is only known when the workflow runs."
            )
            raise WorkflowExtractionError(msg)
    return values


class _UpstreamWalkError(Exception):
    def __init__(
        self, reason: Literal["disconnected", "cycle", "unsupported"], node_name: str, input_name: str
    ) -> None:
        super().__init__(reason, node_name, input_name)
        self.reason = reason
        self.node_name = node_name
        self.input_name = input_name


def _walk_upstream(
    graph: _WorkflowGraph,
    target_node: str,
    input_name: str,
    *,
    input_by_type: dict[str, str],
    stop_types: frozenset[str],
) -> list[str]:
    """Return the wired path from the target through the first node with a stopping type."""
    path = [target_node]
    visited = {target_node}
    node_name = target_node
    node_type = graph.node_types[target_node]
    while node_type not in stop_types:
        connection = graph.incoming(node_name, input_name)
        if connection is None:
            raise _UpstreamWalkError("disconnected", node_name, input_name)
        node_name = connection.source_node
        node_type = graph.node_types.get(node_name, "")
        if node_name in visited:
            raise _UpstreamWalkError("cycle", node_name, input_name)
        visited.add(node_name)
        path.append(node_name)
        if node_type not in stop_types:
            next_input = input_by_type.get(node_type)
            if next_input is None:
                raise _UpstreamWalkError("unsupported", node_name, input_name)
            input_name = next_input
    return path


def _noise_node_feeding(graph: _WorkflowGraph, target_node: str, latent_input: str) -> str:
    """Return the noise node the latent reaching `target_node` starts from.

    Earlier Generate Latent nodes and reroutes keep the latent's size, so they are followed through.
    Raises `_LatentSizeUnknownError` when the latent starts anywhere else, such as Encode Media.
    """
    try:
        path = _walk_upstream(
            graph, target_node, latent_input, input_by_type=LATENT_PASS_THROUGH_INPUTS, stop_types=NOISE_NODE_TYPES
        )
    except _UpstreamWalkError as error:
        label = graph.label(error.node_name)
        if error.reason == "disconnected":
            msg = f"the '{error.input_name}' input of node {label} is not connected"
            raise _LatentSizeUnknownError(msg) from error
        if error.reason == "cycle":
            msg = (
                f"Attempted to trace the latent of node {graph.label(target_node)} in workflow '{graph.path}'. "
                f"Failed because its latent connections loop back to node {label}."
            )
            raise WorkflowExtractionError(msg) from error
        node_type = graph.node_types.get(error.node_name, "")
        msg = (
            f"its latent comes from node {label} of type '{node_type}', which this command "
            "cannot trace back to a Create Noise Latent or Create Empty Latent node"
        )
        raise _LatentSizeUnknownError(msg) from error
    return path[-1]


def _pipeline_chain(graph: _WorkflowGraph, target_node: str) -> list[str]:
    """Follow `target_node`'s `pipeline` input backward to the Pipeline Builder.

    Return any Apply ControlNet and Apply Runtime LoRA nodes closest to the target first,
    with the Pipeline Builder last. Skip pass-through nodes such as reroute dots.
    """
    input_by_type = {
        **PIPELINE_PASS_THROUGH_INPUTS,
        CONTROLNET_BUILDER_NODE_TYPE: "pipeline",
        LORA_ACTIVATION_NODE_TYPE: "pipeline",
    }
    try:
        path = _walk_upstream(
            graph,
            target_node,
            "pipeline",
            input_by_type=input_by_type,
            stop_types=frozenset({PIPELINE_BUILDER_NODE_TYPE}),
        )
    except _UpstreamWalkError as error:
        label = graph.label(error.node_name)
        if error.reason == "disconnected":
            reason = f"the '{error.input_name}' input of node {label} is not connected."
        elif error.reason == "cycle":
            reason = f"its pipeline connections loop back to node {label}."
        else:
            node_type = graph.node_types.get(error.node_name, "")
            reason = f"it passes through node {label} of unsupported type '{node_type}'."
        msg = (
            f"Attempted to resolve the pipeline for node {graph.label(target_node)} in workflow "
            f"'{graph.path}'. Failed because {reason}"
        )
        raise WorkflowExtractionError(msg) from error
    return [node for node in path[1:] if graph.node_types[node] not in PIPELINE_PASS_THROUGH_INPUTS]


def _chain_artifact(graph: _WorkflowGraph, chain: list[str]) -> DiffusionPipelineArtifact:
    artifact = _builder_artifact(graph, chain[-1])
    for node_name in reversed(chain[:-1]):
        if graph.node_types[node_name] == CONTROLNET_BUILDER_NODE_TYPE:
            if isinstance(artifact, ControlNetDiffusionPipelineArtifact):
                msg = (
                    f"Attempted to read Apply ControlNet node {graph.label(node_name)} in workflow '{graph.path}'. "
                    "Failed because its input pipeline already has ControlNets applied, which the node refuses."
                )
                raise WorkflowExtractionError(msg)
            artifact = _add_controlnet_artifact(artifact, _controlnet_models_feeding(graph, node_name))
        else:
            artifact = _activate_loras(artifact, _loras_feeding(graph, node_name))
    return artifact


def _activate_loras(artifact: DiffusionPipelineArtifact, loras: dict[str, LoraSpec]) -> DiffusionPipelineArtifact:
    # As in the Apply Runtime LoRA node: without LoRAs the pipeline passes through unchanged.
    if not loras:
        return artifact
    return artifact.with_additional_runtime_adapter_steps([LoraPipelineRuntimeAdapterStep(loras)])


def _builder_artifact(graph: _WorkflowGraph, builder_node: str) -> DiffusionPipelineArtifact:
    """Rebuild the pipeline description from the builder's settings without loading weights.

    Include wired component overrides and LoRAs fused by the builder, not runtime adapters.
    """
    values = _static_settings(graph, builder_node).copy()
    if "provider" not in values or "pipeline_type" not in values:
        msg = (
            f"Attempted to read pipeline builder {graph.label(builder_node)} in workflow '{graph.path}'. "
            "Failed because it has no saved provider and pipeline_type."
        )
        raise WorkflowExtractionError(msg)
    values["loras"] = list(_loras_feeding(graph, builder_node).values())
    builder = f"pipeline builder {graph.label(builder_node)} in workflow '{graph.path}'"
    return _build_new_workflow_artifact(values, _component_overrides_feeding(graph, builder_node), builder)


def _dimensions(graph: _WorkflowGraph, noise_node: str) -> WorkflowDimensionAssignment:
    """Read the noise node's dimensions without running the workflow.

    Leave runtime-only dimensions unset and record why, so the CLI can explain
    what's missing if no size is supplied on the command line.
    """
    values = graph.parameter_values.get(noise_node, {})
    run_time = [
        f"its '{name}' is wired from node '{value.source_label}' of type '{value.source_type}', whose value is "
        "only known when the workflow runs"
        for name, value in values.items()
        if name in DIMENSION_PARAMETER_NAMES and isinstance(value, _RunTimeValue)
    ]
    missing_reason = None
    if run_time:
        missing_reason = f"Node {graph.label(noise_node)}: " + "; ".join(run_time) + "."
    return WorkflowDimensionAssignment(
        graph.node_labels.get(noise_node, noise_node),
        _integer_value(values.get("width")),
        _integer_value(values.get("height")),
        _integer_value(values.get("num_frames")),
        missing_reason,
    )


def _loras_feeding(graph: _WorkflowGraph, node_name: str) -> dict[str, LoraSpec]:
    # Each entry of the node's `loras` list is read from the Load LoRA node connected to it. The saved
    # value of a connected entry, and of the list as a whole, only records the last run, so it is never
    # used. An entry cannot be filled any other way: the list has no property mode, and the engine
    # clears an entry when its connection is removed, leaving an empty placeholder.
    connected_entries = {
        connection.target_parameter: connection
        for connection in graph.connections
        if connection.target_node == node_name
        and (connection.target_parameter == "loras" or connection.target_parameter.startswith(LORA_ENTRY_PREFIX))
    }
    for name, value in graph.parameter_values.get(node_name, {}).items():
        # Fail if the name has the LoRA prefix, the saved value is non-empty, and nothing is wired to it.
        if not name.startswith(LORA_ENTRY_PREFIX) or name in connected_entries or value in (None, [], {}):
            continue
        msg = (
            f"Attempted to read LoRAs of node {graph.label(node_name)} in workflow '{graph.path}'. Failed "
            f"because its LoRA entry '{name}' has a saved value but nothing is connected to it. A LoRA entry "
            "can only be filled by connecting a Load LoRA node."
        )
        raise WorkflowExtractionError(msg)

    loras: dict[str, LoraSpec] = {}
    for connection in connected_entries.values():
        spec = _lora_from_load_lora_node(graph, node_name, connection)
        # As in the nodes: the last entry wins when two entries name the same file.
        loras[spec.path] = spec
    return loras


def _lora_from_load_lora_node(graph: _WorkflowGraph, node_name: str, connection: _Connection) -> LoraSpec:
    """Follow the wire to Load LoRA and return its adapter spec."""
    source = _through_reroutes(graph, connection).source_node
    source_type = graph.node_types.get(source, "")
    if source_type != "LoadLora":
        msg = (
            f"Attempted to read LoRAs of node {graph.label(node_name)} in workflow '{graph.path}'. Failed "
            f"because one of them comes from node {graph.label(source)} of type '{source_type}', whose value "
            "is only known when the workflow runs."
        )
        raise WorkflowExtractionError(msg)
    values = _static_settings(graph, source)
    file_path = values.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        msg = (
            f"Attempted to read LoRAs of node {graph.label(node_name)} in workflow '{graph.path}'. "
            f"Failed because Load LoRA node {graph.label(source)} has no file selected."
        )
        raise WorkflowExtractionError(msg)
    raw_lora = {
        "path": _expand_component_path(file_path),
        "weight": values.get("weight", 1.0),
        "trigger_phrase": values.get("trigger_phrase") or None,
    }
    try:
        return LoraSpec.from_raw(raw_lora)
    except (TypeError, ValueError) as error:
        msg = f"Attempted to read LoRAs of node {graph.label(node_name)} in workflow '{graph.path}'. Failed because {error}"
        raise WorkflowExtractionError(msg) from error


def _controlnet_models_feeding(graph: _WorkflowGraph, controlnet_builder_node: str) -> list[str]:
    """Follow the builder's `control_nets` inputs and return the selected ControlNet repository IDs."""
    models: list[str] = []
    for connection in graph.connections:
        if connection.target_node != controlnet_builder_node:
            continue
        if not connection.target_parameter.startswith("control_nets"):
            continue
        source = _through_reroutes(graph, connection).source_node
        source_type = graph.node_types.get(source, "")
        if source_type != "ControlNetNode":
            msg = (
                f"Attempted to read ControlNets of node {graph.label(controlnet_builder_node)} in workflow "
                f"'{graph.path}'. Failed because one of them comes from node {graph.label(source)} of type "
                f"'{source_type}', which is not a Load ControlNet node."
            )
            raise WorkflowExtractionError(msg)
        model = _static_settings(graph, source).get("controlnet_model")
        if not isinstance(model, str) or not model:
            msg = (
                f"Attempted to read ControlNets of node {graph.label(controlnet_builder_node)} in workflow "
                f"'{graph.path}'. Failed because Load ControlNet node {graph.label(source)} has no model selected."
            )
            raise WorkflowExtractionError(msg)
        models.append(_parse_model_selection(model)[0])
    if not models:
        msg = (
            f"Attempted to read ControlNets of node {graph.label(controlnet_builder_node)} in workflow '{graph.path}'. "
            "Failed because no ControlNet node with a selected model is connected to it."
        )
        raise WorkflowExtractionError(msg)
    return models


def _component_overrides_feeding(graph: _WorkflowGraph, builder_node: str) -> dict[str, Any]:
    """Read wired component overrides into a dict keyed by slot, e.g. `component_vae` becomes `vae`."""
    overrides: dict[str, Any] = {}
    for connection in graph.connections:
        if connection.target_node != builder_node or not connection.target_parameter.startswith("component_"):
            continue
        source = _through_reroutes(graph, connection).source_node
        source_type = graph.node_types.get(source, "")
        if source_type == "LoadComponent":
            artifact = _model_component_from_values(_static_settings(graph, source))
        elif source_type == "LoadSchedulerComponent":
            node = f"Load Scheduler node {graph.label(source)} in workflow '{graph.path}'"
            artifact = _scheduler_component_from_values(_static_settings(graph, source), node)
        else:
            msg = (
                f"Attempted to read component overrides of pipeline builder {graph.label(builder_node)} in workflow "
                f"'{graph.path}'. Failed because '{connection.target_parameter}' comes from node {graph.label(source)} "
                f"of type '{source_type}', which is not a Load Component or Load Scheduler node."
            )
            raise WorkflowExtractionError(msg)
        # As in the builder node: a component node whose settings are incomplete emits nothing.
        if artifact is not None:
            overrides[connection.target_parameter.removeprefix("component_")] = artifact
    return overrides


def _literal_value_table(tree: ast.Module) -> dict[str, ast.expr]:
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "top_level_unique_values_dict" for target in node.targets)
    ]
    if len(assignments) != 1 or not isinstance(assignments[0].value, ast.Dict):
        raise WorkflowExtractionError("Expected one literal top_level_unique_values_dict in the workflow.")

    table: dict[str, ast.expr] = {}
    for key_node, value_node in zip(assignments[0].value.keys, assignments[0].value.values, strict=True):
        if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
            raise WorkflowExtractionError("Workflow unique-value keys must be string literals.")
        if value_node is not None:
            table[key_node.value] = value_node
    return table


def _resolve_table_entry(node: ast.expr) -> Any:
    # A table entry is a pickle payload or a plain literal. It is never resolved through the
    # table again, so entries that reference each other cannot recurse.
    payload = _literal_pickle_bytes(node)
    if payload is not None:
        return _restricted_loads(payload)
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error:
        raise WorkflowExtractionError("Workflow table entry is not a supported literal expression.") from error


def _resolve_literal_expression(node: ast.expr, values_table: dict[str, ast.expr]) -> Any:
    if (
        isinstance(node, ast.Call)
        and _request_name(node) == "decode_value"
        and len(node.args) == 1
        and not node.keywords
    ):
        node = node.args[0]

    payload = _literal_pickle_bytes(node)
    if payload is not None:
        return _restricted_loads(payload)

    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        if node.value.id != "top_level_unique_values_dict":
            raise WorkflowExtractionError("Workflow value references an unsupported table.")
        key_node = node.slice
        if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
            raise WorkflowExtractionError("Workflow unique-value reference must use a string literal key.")
        value_node = values_table.get(key_node.value)
        if value_node is None:
            raise WorkflowExtractionError(f"Workflow value '{key_node.value}' was not found in its value table.")
        try:
            return _resolve_table_entry(value_node)
        except WorkflowExtractionError as error:
            raise WorkflowExtractionError(
                f"Workflow value '{key_node.value}' is not a supported literal value. {error}"
            ) from error

    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error:
        raise WorkflowExtractionError("Workflow parameter value is not a supported literal expression.") from error


def _node_context_regions(tree: ast.Module) -> list[tuple[int, int, str | None]]:
    regions: list[tuple[int, int, str | None]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.With) or len(node.items) != 1:
            continue
        context = node.items[0].context_expr
        if (
            not isinstance(context, ast.Call)
            or not isinstance(context.func, ast.Attribute)
            or context.func.attr != "node"
        ):
            continue
        if len(context.args) != 1:
            continue
        node_var = context.args[0].id if isinstance(context.args[0], ast.Name) else None
        regions.append((node.lineno, node.end_lineno or node.lineno, node_var))
    return regions


def _node_context_for_line(regions: list[tuple[int, int, str | None]], line: int) -> str | None:
    matches = [region for region in regions if region[0] <= line <= region[1]]
    if not matches:
        return None
    return max(matches, key=lambda region: region[0])[2]


def _request_calls(tree: ast.Module, request_name: str) -> list[ast.Call]:
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and _request_name(node) == request_name]
    return sorted(calls, key=lambda call: (call.lineno, call.col_offset))


def _read_parameter_values(
    path: Path,
    tree: ast.Module,
    node_types: dict[str, str],
    node_labels: dict[str, str],
    values_table: dict[str, ast.expr],
) -> dict[str, dict[str, Any]]:
    regions = _node_context_regions(tree)
    parameter_values: dict[str, dict[str, Any]] = {}
    for request_name in ("AddParameterToNodeRequest", "SetParameterValueRequest"):
        for request in _request_calls(tree, request_name):
            parameter_name = _string_or_name(_keyword_value(request, "parameter_name"))
            if request_name == "AddParameterToNodeRequest":
                node_name = _node_context_for_line(regions, request.lineno)
                value_node = _keyword_value(request, "default_value")
            else:
                output_node = _keyword_value(request, "is_output")
                if isinstance(output_node, ast.Constant) and output_node.value is True:
                    continue
                node_name = _string_or_name(_keyword_value(request, "node_name"))
                value_node = _keyword_value(request, "value")
            if node_name is None or parameter_name is None or not isinstance(value_node, ast.expr):
                continue
            if not _is_read_parameter(node_types.get(node_name, ""), parameter_name):
                continue
            try:
                value = _resolve_literal_expression(value_node, values_table)
            except WorkflowExtractionError as error:
                if parameter_name in DIMENSION_PARAMETER_NAMES or node_types.get(node_name) in VALUE_NODE_PARAMETERS:
                    continue
                label = node_labels.get(node_name, node_name)
                msg = (
                    f"Attempted to read parameter '{parameter_name}' of node '{label}' in workflow '{path}'. "
                    f"Failed because {error}"
                )
                raise WorkflowExtractionError(msg) from error
            parameter_values.setdefault(node_name, {})[parameter_name] = value
    return parameter_values


def _is_read_parameter(node_type: str, parameter_name: str) -> bool:
    if node_type in LORA_LIST_NODE_TYPES and parameter_name.startswith(LORA_ENTRY_PREFIX):
        return True
    return parameter_name in _READ_PARAMETERS.get(node_type, frozenset())


def _read_connections(tree: ast.Module) -> list[_Connection]:
    connections: list[_Connection] = []
    for request in _request_calls(tree, "CreateConnectionRequest"):
        source_node = _string_or_name(_keyword_value(request, "source_node_name"))
        source_parameter = _string_or_name(_keyword_value(request, "source_parameter_name"))
        target_node = _string_or_name(_keyword_value(request, "target_node_name"))
        target_parameter = _string_or_name(_keyword_value(request, "target_parameter_name"))
        if source_node is None or source_parameter is None or target_node is None or target_parameter is None:
            continue
        connections.append(_Connection(source_node, source_parameter, target_node, target_parameter))
    return connections


def _collect_nodes(tree: ast.Module) -> tuple[dict[str, str], dict[str, str]]:
    node_types: dict[str, str] = {}
    labels: dict[str, str] = {}
    for statement in ast.walk(tree):
        if not isinstance(statement, ast.Assign):
            continue
        created = _node_from_create_assignment(statement)
        if created is None:
            continue
        node_name, node_type, label = created
        node_types[node_name] = node_type
        if label:
            labels[node_name] = label
    return node_types, labels


def _component_slot(values: dict[str, Any]) -> str | None:
    component_display_name = values.get("component")
    if not isinstance(component_display_name, str):
        return None
    for slot, display_name in SLOT_DISPLAY_NAMES.items():
        if component_display_name == display_name:
            return slot
    return None


def _model_component_from_values(values: dict[str, Any]) -> ModelComponentArtifact | None:
    slot = _component_slot(values)
    source_type = values.get("source_type")
    if slot is None:
        return None

    kind = re.sub(r"_\d+$", "", slot)
    if kind == "tokenizer":
        artifact_class = TokenizerComponentArtifact
    elif kind == "text_encoder":
        artifact_class = TextEncoderComponentArtifact
    else:
        artifact_class = ModelComponentArtifact

    if source_type == "Local Folder":
        folder_path = values.get("folder_path")
        if not isinstance(folder_path, str) or not folder_path:
            return None
        folder_path = _expand_component_path(folder_path)
        return artifact_class(
            load_id=_component_load_id("local_folder", slot, folder_path, "", "", ""),
            source_type=ComponentSourceType.LOCAL_DIR,
            component=slot,
            file_path=_expand_component_path(folder_path),
        )

    if source_type == "HuggingFace Repo":
        repo_id = values.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id:
            return None
        revision = values.get("revision") or "main"
        subfolder = values.get("subfolder") or ""
        if not isinstance(revision, str) or not isinstance(subfolder, str):
            return None
        return artifact_class(
            load_id=_component_load_id("hf_repo", slot, "", "", repo_id, revision, subfolder),
            source_type=ComponentSourceType.HF_REPO,
            component=slot,
            repo_ref=HFRepoRef(repo_id=repo_id, revision=revision, subfolder=subfolder),
        )

    if source_type == "Single File" and kind != "tokenizer":
        file_path = values.get("file_path")
        if not isinstance(file_path, str) or not file_path:
            return None
        config_source = values.get("config_source")
        if not isinstance(config_source, str) or not config_source:
            config_source = None
        file_path = _expand_component_path(file_path)
        if config_source is not None:
            config_source = _expand_component_path(config_source)
        return artifact_class(
            load_id=_component_load_id("single_file", slot, file_path, config_source or "", "", ""),
            source_type=ComponentSourceType.SINGLE_FILE,
            component=slot,
            file_path=file_path,
            config_source=config_source,
        )
    return None


def _scheduler_component_from_values(values: dict[str, Any], node: str) -> SchedulerComponentArtifact | None:
    scheduler_class = values.get("scheduler_class")
    source_type = values.get("source_type")
    if not isinstance(scheduler_class, str) or not scheduler_class:
        return None

    if source_type == "Text Config":
        raw_config = values.get("text_config")
        config: dict[str, Any] | None = None
        if isinstance(raw_config, str) and raw_config:
            try:
                config = json.loads(raw_config)
            except json.JSONDecodeError as error:
                msg = f"Attempted to read {node}. Failed because its text_config is not valid JSON: {error}"
                raise WorkflowExtractionError(msg) from error
            if not isinstance(config, dict):
                msg = f"Attempted to read {node}. Failed because its text_config is not a JSON object."
                raise WorkflowExtractionError(msg)
        if not config:
            config = None
        text_config = json.dumps(config, sort_keys=True) if config is not None else ""
        return SchedulerComponentArtifact(
            load_id=_component_load_id("text_config", "scheduler", "", "", "", "", text_config),
            source_type=ComponentSourceType.RAW_CONFIG,
            component="scheduler",
            scheduler_class=scheduler_class,
            text_config=config,
        )

    if source_type == "HuggingFace Repo":
        repo_id = values.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id:
            return None
        revision = values.get("revision") or "main"
        subfolder = values.get("subfolder") or "scheduler"
        if not isinstance(revision, str) or not isinstance(subfolder, str):
            return None
        return SchedulerComponentArtifact(
            load_id=_component_load_id("hf_repo", "scheduler", "", "", repo_id, revision, subfolder),
            source_type=ComponentSourceType.HF_REPO,
            component="scheduler",
            scheduler_class=scheduler_class,
            repo_ref=HFRepoRef(repo_id=repo_id, revision=revision, subfolder=subfolder),
        )

    if source_type == "Local Path":
        config_path = values.get("config_path")
        if not isinstance(config_path, str) or not config_path:
            return None
        config_path = _expand_component_path(config_path)
        return SchedulerComponentArtifact(
            load_id=_component_load_id("local_path", "scheduler", config_path, "", "", ""),
            source_type=ComponentSourceType.LOCAL_DIR,
            component="scheduler",
            scheduler_class=scheduler_class,
            config_source=config_path,
        )
    return None


def _component_load_id(
    source_type: str,
    component: str,
    path: str,
    config_source: str,
    repo_id: str,
    revision: str,
    subfolder: str = "",
    text_config: str = "",
) -> str:
    payload = "|".join([source_type, component, path, config_source, repo_id, revision, subfolder, text_config])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _expand_component_path(value: str) -> str:
    if "{" not in value:
        return value
    macro_match = re.match(r"^\{workspace_dir\}(.*)$", value)
    if macro_match is None:
        return value
    workspace = os.environ.get("GRIPTAPE_WORKSPACE_DIR")
    if workspace is None:
        return value
    return str(Path(workspace) / macro_match.group(1).lstrip("/\\"))


def _build_new_workflow_artifact(
    values: dict[str, Any],
    component_overrides: dict[str, Any],
    builder: str,
) -> DiffusionPipelineArtifact:
    provider_value = values["provider"]
    pipeline_type = values["pipeline_type"]
    model_value = values.get("model")
    if (
        not isinstance(provider_value, str)
        or not provider_value
        or not isinstance(pipeline_type, str)
        or not pipeline_type
    ):
        msg = f"Attempted to read {builder}. Failed because its provider and pipeline_type must be non-empty text."
        raise WorkflowExtractionError(msg)

    try:
        provider = Provider(provider_value)
        pipeline_type_parameters = MODULAR_PIPELINE_TYPE_PROVIDER_MAP[provider]
        parameters_class = pipeline_type_parameters.get_pipeline_type_dict()[pipeline_type]
    except (ValueError, KeyError) as error:
        msg = (
            f"Attempted to read {builder}. Failed with provider='{provider_value}' pipeline_type='{pipeline_type}' "
            "because that pipeline is not supported."
        )
        raise WorkflowExtractionError(msg) from error

    # As in the builder node: once every component slot is overridden the pipeline is built from the
    # overrides alone and the selected model is not used.
    slots = parameters_class.get_component_slots()
    if parameters_class.supports_build_from_overrides_only() and slots and set(slots) <= set(component_overrides):
        build_data = {
            "_component_overrides": component_overrides,
            "_all_overrides": True,
        }
        return _build_artifact(
            parameters_class,
            pipeline_type,
            provider_value,
            "",
            "",
            "",
            values,
            build_data,
            component_overrides,
        )

    if not isinstance(model_value, str) or not model_value:
        msg = f"Attempted to read {builder}. Failed because no model is selected and not every component is overridden."
        raise WorkflowExtractionError(msg)

    repo_id, pinned_revision = _parse_model_selection(model_value)
    revision = pinned_revision or _cached_revision(repo_id) or "main"
    build_data = parameters_class.build_data(repo_id, revision)
    return _build_artifact(
        parameters_class,
        pipeline_type,
        provider_value,
        model_value,
        repo_id,
        revision,
        values,
        build_data,
        component_overrides,
    )


def _cached_revision(repo_id: str) -> str | None:
    # As in the builder node: a model selected without a pinned revision resolves to the snapshot
    # held in the local Hugging Face cache, which need not be what `main` points at.
    cached = list_repo_revisions_in_cache(repo_id)
    if not cached:
        return None
    return cached[0][1]


def _add_controlnet_artifact(
    base_artifact: DiffusionPipelineArtifact, controlnet_models: list[str]
) -> ControlNetDiffusionPipelineArtifact:
    digest = hashlib.sha256(json.dumps({"control_nets": controlnet_models}, sort_keys=True).encode()).hexdigest()
    return ControlNetDiffusionPipelineArtifact(
        base_artifact=base_artifact,
        controlnet_models=controlnet_models,
        config_hash=f"{base_artifact.config_hash}--ControlNet--{digest}",
    )


def _parse_model_selection(value: str) -> tuple[str, str | None]:
    match = re.fullmatch(r"(.+?) \(([a-f0-9]{40})\)", value)
    if match is None:
        return value, None
    return match.group(1), match.group(2)


def _build_artifact(
    parameters_class: type,
    pipeline_type: str,
    provider: str,
    model_value: str,
    repo_id: str,
    revision: str | None,
    values: dict[str, Any],
    build_data: dict[str, Any],
    component_overrides: dict[str, Any],
) -> DiffusionPipelineArtifact:
    loras = {spec.path: spec.weight for spec in values["loras"]}

    optimization_kwargs = {
        "memory_optimization_strategy": values.get("memory_optimization_strategy", "Manual"),
        "attention_slicing": values.get("attention_slicing", False),
        "vae_slicing": values.get("vae_slicing", False),
        "vae_tiling": values.get("vae_tiling", False),
        "transformer_layerwise_casting": values.get("transformer_layerwise_casting", False),
        "cpu_offload_strategy": values.get("cpu_offload_strategy", "None"),
        "quantization_mode": values.get("quantization_mode", "None"),
    }
    pipeline_name = parameters_class.pipeline_name()
    # A quantized override (GGUF) marks the whole pipeline pre-quantized and rules out layerwise
    # casting, exactly as the builder node decides it.
    override_is_quantized = any(artifact.is_quantized for artifact in component_overrides.values())
    if build_data.get("_all_overrides"):
        config_kwargs = {"provider": provider}
        for slot, artifact in component_overrides.items():
            config_kwargs[f"component_override_{slot}"] = artifact.load_id
        identity = BasePipelineIdentity(
            pipeline_name=pipeline_name,
            config_kwargs=config_kwargs,
            loras=loras,
            optimization_kwargs=optimization_kwargs,
            torch_dtype="bfloat16",
        )
        return DiffusionPipelineArtifact(
            pipeline_name=pipeline_name,
            config_hash=identity.cache_key(),
            builder_module=parameters_class.__module__,
            builder_class_name=parameters_class.__name__,
            build_data=build_data,
            loras=loras,
            optimization_kwargs=optimization_kwargs,
            is_prequantized=override_is_quantized,
            supports_layerwise_casting=not override_is_quantized,
            requires_device_map=parameters_class.requires_device_map(),
        )
    config_kwargs = parameters_class.config_kwargs(model_value)
    config_kwargs["provider"] = provider
    for slot, artifact in component_overrides.items():
        config_kwargs[f"component_override_{slot}"] = artifact.load_id
    identity = BasePipelineIdentity(
        pipeline_name=pipeline_name,
        config_kwargs=config_kwargs,
        loras=loras,
        optimization_kwargs=optimization_kwargs,
        torch_dtype="bfloat16",
    )
    prequantized = parameters_class.is_prequantized_repo(repo_id) or override_is_quantized
    requires_device_map = parameters_class.requires_device_map()

    return DiffusionPipelineArtifact(
        pipeline_name=pipeline_name,
        config_hash=identity.cache_key(),
        builder_module=parameters_class.__module__,
        builder_class_name=parameters_class.__name__,
        build_data={**build_data, "_component_overrides": component_overrides} if component_overrides else build_data,
        loras=loras,
        optimization_kwargs=optimization_kwargs,
        is_prequantized=prequantized,
        supports_layerwise_casting=parameters_class.supports_layerwise_casting() and not override_is_quantized,
        requires_device_map=requires_device_map,
    )


def _deduplicate_builders(builders: list[WorkflowBuilder]) -> list[WorkflowBuilder]:
    unique: dict[tuple[str, str | None, str, int | None, int | None, int | None], WorkflowBuilder] = {}
    for builder in builders:
        dimensions = builder.dimensions
        # Runtime LoRAs do not change the config hash, so they are part of the identity here.
        runtime_steps = [step.metadata for step in builder.artifact.runtime_adapter_steps()]
        key = (
            builder.artifact.pipeline_name,
            builder.artifact.config_hash,
            json.dumps(runtime_steps, sort_keys=True),
            dimensions.width,
            dimensions.height,
            dimensions.num_frames,
        )
        unique.setdefault(key, builder)
    return list(unique.values())
