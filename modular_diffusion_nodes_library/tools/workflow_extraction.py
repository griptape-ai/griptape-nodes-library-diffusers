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
from modular_diffusion_nodes_library.nodes import load_component_node, load_scheduler_component_node
from modular_diffusion_nodes_library.parameters.pipelinetype_parameters import MODULAR_PIPELINE_TYPE_PROVIDER_MAP
from modular_diffusion_nodes_library.parameters.providers import Provider
from modular_diffusion_nodes_library.utils.lora_apply_utils import LoraPipelineRuntimeAdapterStep
from modular_diffusion_nodes_library.utils.lora_spec import LoraSpec

# Nodes that output a value typed on them, and the parameter holding it. A setting wired from one of
# these is read from it; a setting wired from any other node is only known when the workflow runs.
VALUE_NODE_PARAMETERS = {
    "IntegerInput": "integer",
    "FloatInput": "float",
    "BoolInput": "bool",
    "TextInput": "text",
    "JsonInput": "json",
}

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
        {"component", "source_type", "file_path", "config", "component_folder", "repo_id", "revision", "subfolder"}
    ),
    "LoadSchedulerComponent": frozenset(
        {"scheduler_class", "source_type", "scheduler_config", "config", "repo_id", "revision", "subfolder"}
    ),
    "ControlNetNode": frozenset({"controlnet_model"}),
    "LoadLora": frozenset({"file_path", "weight", "trigger_phrase"}),
    **{node_type: frozenset({parameter}) for node_type, parameter in VALUE_NODE_PARAMETERS.items()},
}
# Each entry of the `loras` list on these nodes is its own parameter, named with this prefix.
LORA_LIST_NODE_TYPES = frozenset({"LatentDiffusionPipelineBuilderNode", "LoraActivationPipelineNode"})
LORA_ENTRY_PREFIX = "loras_ParameterListUniqueParamID_"
DIMENSION_PARAMETER_NAMES = ("width", "height", "num_frames")

PIPELINE_BUILDER_NODE_TYPE = "LatentDiffusionPipelineBuilderNode"
CONTROLNET_BUILDER_NODE_TYPE = "ControlNetDiffusionPipelineBuilderNode"
LORA_ACTIVATION_NODE_TYPE = "LoraActivationPipelineNode"
NOISE_NODE_TYPES = frozenset({"NoiseLatentNode", "EmptyLatentNode"})
GENERATE_NODE_TYPE = "DiffusionPipelineGenerateLatentNode"
REROUTE_NODE_TYPE = "DotNode"
# Node groups that run their members as a subflow. The engine routes every wire that crosses the
# group's border through a proxy port on the group node: the outside wire goes into the port and the
# port feeds the inside node, under the same name. A port nothing is wired into is the group's own,
# such as a ForEach group's current item, and is not passed through. A node is a group when the
# engine saved `is_node_group` in its metadata, or, for files saved without it, when its type is
# one of the standard library's group types below.
SUBFLOW_GROUP_NODE_TYPES = frozenset(
    {"StandardSubflowNodeGroup", "ForEachGroupNode", "ForLoopGroupNode", "RetryGroupNode"}
)
# Estimate targets, the nodes that run a pipeline on a latent, and the name of their latent input.
TARGET_LATENT_INPUTS = {
    GENERATE_NODE_TYPE: "input_latent",
    "PipelineMemoryEstimateNode": "input_latent",
}
# Nodes that hand a pipeline on unchanged, and the input it comes in on.
PIPELINE_PASS_THROUGH_INPUTS = {
    **dict.fromkeys(
        [
            *NOISE_NODE_TYPES,
            GENERATE_NODE_TYPE,
            "VaeDecodeNode",
            "DecodeHdrNode",
            "VaeEncodeNode",
            "VaeMaskEncodeNode",
            "PipelineMemoryEstimateNode",
            "MediaGenConditioningNode",
        ],
        "pipeline",
    ),
    REROUTE_NODE_TYPE: "value",
}
# Nodes whose output latent is the same size as their input latent, and that input. Latent math
# requires both operands to have the same shape, Composite keeps the destination's shape, and Set
# Latent Mask wraps its input latent with a mask.
LATENT_PASS_THROUGH_INPUTS = {
    GENERATE_NODE_TYPE: "input_latent",
    REROUTE_NODE_TYPE: "value",
    "SetLatentMaskNode": "input_latent",
    "AddLatentsNode": "left_latent",
    "SubtractLatentsNode": "left_latent",
    "MultiplyLatentsNode": "left_latent",
    "LatentCompositeMaskNode": "destination_latent",
}


class WorkflowExtractionError(ValueError):
    """Raised when a workflow source does not contain supported static data."""


class _UnreadableValueError(Exception):
    """A saved value could not be decoded. The message completes "could not be read: ..."."""


class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickles plain values only: numbers, text, booleans and containers of them.

    Every setting the reader uses is one of those, so a class or function named in a pickle is never
    looked up.
    """

    def find_class(self, module: str, name: str) -> Any:
        msg = f"its pickle names '{module}.{name}', and only plain values are unpickled"
        raise _UnreadableValueError(msg)


def _restricted_loads(payload: bytes) -> Any:
    try:
        return _RestrictedUnpickler(io.BytesIO(payload)).load()
    except (
        EOFError,
        pickle.PickleError,
        ValueError,
        TypeError,
        ImportError,
        AttributeError,
        IndexError,
        OverflowError,
        MemoryError,
    ) as error:
        msg = f"its pickle could not be decoded ({error})"
        raise _UnreadableValueError(msg) from error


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


@dataclass(frozen=True)
class _CreatedNode:
    # The variable the workflow source assigns the node to, e.g. "node0_name".
    name: str
    node_type: str
    # The name the editor shows, when the source gives one, e.g. "Create Noise Latents".
    label: str | None
    # Whether the node is a group, whose wires pass through proxy ports. See SUBFLOW_GROUP_NODE_TYPES.
    is_group: bool


def _metadata_flag(metadata: ast.AST | None, key: str) -> bool:
    """Return whether a literal metadata dict sets `key` to True. No other entry is evaluated."""
    if not isinstance(metadata, ast.Dict):
        return False
    for key_node, value_node in zip(metadata.keys, metadata.values, strict=True):
        if isinstance(key_node, ast.Constant) and key_node.value == key:
            return isinstance(value_node, ast.Constant) and value_node.value is True
    return False


def _node_from_create_assignment(statement: ast.Assign) -> _CreatedNode | None:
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
    label = None
    if isinstance(label_node, ast.Constant) and isinstance(label_node.value, str):
        label = label_node.value
    is_group = node_type in SUBFLOW_GROUP_NODE_TYPES or _metadata_flag(
        _keyword_value(request, "metadata"), "is_node_group"
    )
    return _CreatedNode(targets[0], node_type, label, is_group)


@dataclass(frozen=True)
class WorkflowDimensionAssignment:
    node_name: str
    width: int | None
    height: int | None
    num_frames: int | None
    # Why a missing size is missing, for the message asking for --width, --height or --num-frames.
    missing_reason: str | None = None


@dataclass(frozen=True)
class WorkflowEstimateTarget:
    """One generation to estimate: the pipeline wired into it and the size its latent starts with."""

    artifact: DiffusionPipelineArtifact
    dimensions: WorkflowDimensionAssignment


@dataclass(frozen=True)
class WorkflowMemoryInput:
    """All source-only inputs needed to perform one memory estimate."""

    workflow_path: Path
    targets: list[WorkflowEstimateTarget]
    warnings: list[str] = field(default_factory=list)


class _LatentSizeUnknownError(Exception):
    """The latent reaching an estimate target only gets its size when the workflow runs."""


class _PipelineUntraceableError(Exception):
    """The pipeline reaching an estimate target cannot be traced back to a Build Pipeline node."""


@dataclass(frozen=True)
class _Setting:
    """One setting of a node before the workflow runs: its value, or why it has none yet.

    `unknown` completes the sentence "its '<setting>' ...", for example "is wired from node 'Start Flow'
    of type 'StartFlow', whose value is only known when the workflow runs".
    """

    value: Any = None
    unknown: str | None = None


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

    _require_schema_version(path, source)
    graph = _read_graph(path, tree)

    targets: list[WorkflowEstimateTarget] = []
    warnings: list[str] = []
    for node_name, node_type in graph.node_types.items():
        # Find the port to trace for latent dimensions, e.g. Generate Latent's "input_latent".
        latent_input = TARGET_LATENT_INPUTS.get(node_type)
        if latent_input is None:
            continue
        try:
            noise_node = _noise_node_feeding(graph, node_name, latent_input)
            chain = _pipeline_chain(graph, node_name)
        except (_LatentSizeUnknownError, _PipelineUntraceableError) as reason:
            warnings.append(f"Skipped node {graph.label(node_name)}: {reason}.")
            continue
        artifact = _chain_artifact(graph, chain)
        targets.append(WorkflowEstimateTarget(artifact, _dimensions(graph, noise_node)))

    if not targets:
        msg = " ".join(
            [
                f"Attempted to find an estimate target in workflow '{path}'. Failed because no Generate Latent",
                "or Estimate Pipeline Memory node can be traced back to both a Build Pipeline node and a",
                "Create Noise Latent or Create Empty Latent node.",
                *warnings,
            ]
        )
        raise WorkflowExtractionError(msg)
    return WorkflowMemoryInput(path, _deduplicate_targets(targets), warnings)


_SCHEMA_VERSION_PATTERN = re.compile(r'^# schema_version = "([0-9]+(?:\.[0-9]+){1,2})"$', re.MULTILINE)


def _require_schema_version(path: Path, source: str) -> None:
    if _SCHEMA_VERSION_PATTERN.search(source) is None:
        msg = f"Attempted to read workflow '{path}'. Failed because it has no valid '# schema_version' line."
        raise WorkflowExtractionError(msg)


@dataclass(frozen=True)
class _Connection:
    source_node: str
    source_parameter: str
    target_node: str
    target_parameter: str


@dataclass(frozen=True)
class _WorkflowGraph:
    """What the workflow source states: its nodes, the values saved on them, and their connections."""

    # Source file named in errors, e.g. Path("workflows/templates/Text2Image.py").
    path: Path

    # Node kinds used to recognize estimate targets, e.g. {"node0_name": "NoiseLatentNode"}.
    node_types: dict[str, str]

    # Editor names used in messages, e.g. {"node0_name": "Create Noise Latents"}.
    node_labels: dict[str, str]

    # Decoded values saved on the nodes, e.g. {"node0_name": {"width": 1024}}. The saved value of a wired
    # input only records the last run, so settings are read with `_setting` and `_settings`, which
    # follow the wires.
    saved_values: dict[str, dict[str, Any]]

    # Saved values that could not be decoded, and why, e.g. {"node0_name": {"width": "could not be read: ..."}}.
    unreadable_values: dict[str, dict[str, str]]

    # Wires followed upstream, e.g. node18_name.pipeline -> node0_name.pipeline.
    connections: list[_Connection]

    # Group nodes, whose proxy ports hand on what is wired into them, e.g. {"node31_name"}.
    group_nodes: frozenset[str]

    def label(self, node_name: str) -> str:
        """The node's name as the editor shows it, falling back to its name in the workflow source."""
        return f"'{self.node_labels.get(node_name, node_name)}'"

    def incoming(self, node_name: str, parameter_name: str) -> _Connection | None:
        for connection in self.connections:
            if connection.target_node == node_name and connection.target_parameter == parameter_name:
                return connection
        return None


def _read_graph(path: Path, tree: ast.Module) -> _WorkflowGraph:
    nodes = _created_nodes(tree)
    node_types = {node.name: node.node_type for node in nodes}
    node_labels = {node.name: node.label for node in nodes if node.label}
    group_nodes = frozenset(node.name for node in nodes if node.is_group)
    saved = _read_saved_values(tree, node_types, _literal_value_table(path, tree))
    return _WorkflowGraph(
        path, node_types, node_labels, saved.values, saved.unreadable, _read_connections(tree), group_nodes
    )


def _setting(graph: _WorkflowGraph, node_name: str, parameter_name: str) -> _Setting:
    """Return one setting of a node: what its wire delivers, or with no wire the value saved on it."""
    connection = graph.incoming(node_name, parameter_name)
    if connection is not None:
        return _wired_setting(graph, connection, visited={node_name})
    unreadable = graph.unreadable_values.get(node_name, {}).get(parameter_name)
    if unreadable is not None:
        return _Setting(unknown=unreadable)
    return _Setting(value=graph.saved_values.get(node_name, {}).get(parameter_name))


def _wired_setting(graph: _WorkflowGraph, connection: _Connection, visited: set[str]) -> _Setting:
    """Follow reroutes and value nodes to a saved value, or say why the wire has no value yet."""
    connection = _through_reroutes(graph, connection)
    source = connection.source_node
    if source in visited:
        msg = (
            f"Attempted to read the settings wired into node {graph.label(connection.target_node)} in workflow "
            f"'{graph.path}'. Failed because the wires loop back to node {graph.label(source)}."
        )
        raise WorkflowExtractionError(msg)
    source_type = graph.node_types.get(source, "")
    source_label = graph.node_labels.get(source, source)
    value_parameter = VALUE_NODE_PARAMETERS.get(source_type)
    if value_parameter is None or connection.source_parameter != value_parameter:
        return _Setting(
            unknown=f"is wired from node '{source_label}' of type '{source_type}', whose value is only known "
            "when the workflow runs"
        )
    upstream = graph.incoming(source, value_parameter)
    if upstream is not None:
        return _wired_setting(graph, upstream, visited | {source})
    unreadable = graph.unreadable_values.get(source, {}).get(value_parameter)
    if unreadable is not None:
        return _Setting(unknown=f"is wired from node '{source_label}', whose value {unreadable}")
    return _Setting(value=graph.saved_values.get(source, {}).get(value_parameter))


def _group_proxy_input(graph: _WorkflowGraph, connection: _Connection) -> _Connection | None:
    """Return the wire into the group proxy port `connection` comes from, or None if it is not one."""
    if connection.source_node not in graph.group_nodes:
        return None
    return graph.incoming(connection.source_node, connection.source_parameter)


def _through_reroutes(graph: _WorkflowGraph, connection: _Connection) -> _Connection:
    """Return the connection that feeds `connection` once reroute dots and group proxy ports are skipped."""
    # Errors name the node whose input is being followed, not the last hop reached.
    start_label = graph.label(connection.target_node)
    visited: set[tuple[str, str]] = set()
    while True:
        source = connection.source_node
        step = (source, connection.source_parameter)
        if graph.node_types.get(source) == REROUTE_NODE_TYPE:
            upstream = graph.incoming(source, "value")
            if upstream is None:
                msg = (
                    f"Attempted to follow the wire into node {start_label} in workflow "
                    f"'{graph.path}'. Failed because reroute node {graph.label(source)} on the way has no input."
                )
                raise WorkflowExtractionError(msg)
        else:
            upstream = _group_proxy_input(graph, connection)
            if upstream is None:
                break
        if step in visited:
            msg = (
                f"Attempted to follow the wire into node {start_label} in workflow "
                f"'{graph.path}'. Failed because the wires loop back to node {graph.label(source)}."
            )
            raise WorkflowExtractionError(msg)
        visited.add(step)
        connection = upstream
    return connection


def _settings(graph: _WorkflowGraph, node_name: str, only: frozenset[str] | None = None) -> dict[str, Any]:
    """Return the node's settings as they are before the workflow runs, following the wires into them.

    Raise if one of them has no value yet. LoRA list entries are left out: `_loras_feeding` reads those.
    With `only`, settings outside it are not read, so a stale wire into one of them is ignored.
    """
    node_type = graph.node_types.get(node_name, "")
    wired = [
        connection.target_parameter
        for connection in graph.connections
        if connection.target_node == node_name and _is_read_parameter(node_type, connection.target_parameter)
    ]
    names = [*graph.saved_values.get(node_name, {}), *graph.unreadable_values.get(node_name, {}), *wired]
    settings: dict[str, Any] = {}
    for name in dict.fromkeys(names):
        if name.startswith(LORA_ENTRY_PREFIX):
            continue
        if only is not None and name not in only:
            continue
        setting = _setting(graph, node_name, name)
        if setting.unknown is not None:
            msg = (
                f"Attempted to read node {graph.label(node_name)} in workflow '{graph.path}'. Failed because its "
                f"'{name}' {setting.unknown}."
            )
            raise WorkflowExtractionError(msg)
        if setting.value is not None:
            settings[name] = setting.value
    return settings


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
    """Return the wired path from the target through the first node with a stopping type.

    Group proxy ports are passed through. A path can enter and leave the same group, so a loop is a
    node reached again through the same input.
    """
    path = [target_node]
    # (node, the input the walk continues from); None for a node the walk stops at or cannot pass.
    visited: set[tuple[str, str | None]] = {(target_node, input_name)}
    node_name = target_node
    node_type = graph.node_types[target_node]
    while node_type not in stop_types:
        connection = graph.incoming(node_name, input_name)
        if connection is None:
            raise _UpstreamWalkError("disconnected", node_name, input_name)
        node_name = connection.source_node
        node_type = graph.node_types.get(node_name, "")
        if _group_proxy_input(graph, connection) is not None:
            next_input = connection.source_parameter
        else:
            next_input = input_by_type.get(node_type)
        if (node_name, next_input) in visited:
            raise _UpstreamWalkError("cycle", node_name, input_name)
        visited.add((node_name, next_input))
        path.append(node_name)
        if node_type not in stop_types:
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
    Raises `_PipelineUntraceableError` when the input is unwired or passes through a node this
    command cannot follow, so that only this target is skipped.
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
            msg = f"the '{error.input_name}' input of node {label} is not connected"
            raise _PipelineUntraceableError(msg) from error
        if error.reason == "cycle":
            msg = (
                f"Attempted to resolve the pipeline for node {graph.label(target_node)} in workflow "
                f"'{graph.path}'. Failed because its pipeline connections loop back to node {label}."
            )
            raise WorkflowExtractionError(msg) from error
        node_type = graph.node_types.get(error.node_name, "")
        msg = (
            f"its pipeline passes through node {label} of unsupported type '{node_type}', which this command "
            "cannot trace back to a Build Pipeline node"
        )
        raise _PipelineUntraceableError(msg) from error
    return [
        node
        for node in path[1:]
        if graph.node_types[node] not in PIPELINE_PASS_THROUGH_INPUTS and node not in graph.group_nodes
    ]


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
    values = _settings(graph, builder_node)
    if "provider" not in values or "pipeline_type" not in values:
        msg = (
            f"Attempted to read pipeline builder {graph.label(builder_node)} in workflow '{graph.path}'. "
            "Failed because it has no saved provider and pipeline_type."
        )
        raise WorkflowExtractionError(msg)
    values["loras"] = list(_loras_feeding(graph, builder_node).values())
    builder = f"pipeline builder {graph.label(builder_node)} in workflow '{graph.path}'"
    return _artifact_from_builder_settings(values, _component_overrides_feeding(graph, builder_node), builder)


def _dimensions(graph: _WorkflowGraph, noise_node: str) -> WorkflowDimensionAssignment:
    """Read the noise node's dimensions without running the workflow.

    Leave a dimension that has no value yet unset and record why, so the CLI can explain
    what's missing if no size is supplied on the command line.
    """
    sizes = {name: _setting(graph, noise_node, name) for name in DIMENSION_PARAMETER_NAMES}
    unknown = [f"its '{name}' {size.unknown}" for name, size in sizes.items() if size.unknown is not None]
    missing_reason = None
    if unknown:
        missing_reason = f"Node {graph.label(noise_node)}: " + "; ".join(unknown) + "."
    return WorkflowDimensionAssignment(
        graph.node_labels.get(noise_node, noise_node),
        _integer_value(sizes["width"].value),
        _integer_value(sizes["height"].value),
        _integer_value(sizes["num_frames"].value),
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
    # An entry holds something when its saved value is not empty, or is there but could not be decoded.
    filled = [name for name, value in graph.saved_values.get(node_name, {}).items() if value not in (None, [], {})]
    filled.extend(graph.unreadable_values.get(node_name, {}))
    for name in filled:
        # Fail if the name has the LoRA prefix, the saved value is non-empty, and nothing is wired to it.
        if not name.startswith(LORA_ENTRY_PREFIX) or name in connected_entries:
            continue
        msg = (
            f"Attempted to read LoRAs of node {graph.label(node_name)} in workflow '{graph.path}'. Failed "
            f"because its LoRA entry '{name}' has a saved value but nothing is connected to it. A LoRA entry "
            "can only be filled by connecting a Load LoRA node."
        )
        raise WorkflowExtractionError(msg)

    loras: dict[str, LoraSpec] = {}
    for connection in connected_entries.values():
        sources = _list_item_sources(
            graph, connection, list_node_types=LORA_LIST_NODE_TYPES, list_name="loras", visited=frozenset({node_name})
        )
        for source in sources:
            spec = _lora_from_load_lora_node(graph, node_name, source)
            loras[spec.path] = spec
    return loras


def _list_item_sources(
    graph: _WorkflowGraph,
    connection: _Connection,
    *,
    list_node_types: frozenset[str],
    list_name: str,
    visited: frozenset[str],
) -> list[_Connection]:
    """Return the wires that deliver the items `connection` brings into a list, such as `loras`.

    The list on a node in `list_node_types` is an input and an output, and the engine hands its value on:
    the whole list from its own port, one entry from that entry's port. A list arriving at an entry adds
    its items. So a wire from such a node is followed back to the wires into that list or entry.
    """
    connection = _through_reroutes(graph, connection)
    source = connection.source_node
    entry_prefix = f"{list_name}_"
    is_list_port = connection.source_parameter == list_name or connection.source_parameter.startswith(entry_prefix)
    if graph.node_types.get(source) not in list_node_types or not is_list_port:
        return [connection]
    if source in visited:
        msg = (
            f"Attempted to follow the '{list_name}' wires into node {graph.label(connection.target_node)} in workflow "
            f"'{graph.path}'. Failed because they loop back to node {graph.label(source)}."
        )
        raise WorkflowExtractionError(msg)
    if connection.source_parameter == list_name:
        upstream = [
            wire
            for wire in graph.connections
            if wire.target_node == source
            and (wire.target_parameter == list_name or wire.target_parameter.startswith(entry_prefix))
        ]
    else:
        entry_wire = graph.incoming(source, connection.source_parameter)
        upstream = [entry_wire] if entry_wire is not None else []
    sources: list[_Connection] = []
    for wire in upstream:
        sources.extend(
            _list_item_sources(
                graph, wire, list_node_types=list_node_types, list_name=list_name, visited=visited | {source}
            )
        )
    return sources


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
    values = _settings(graph, source)
    file_path = values.get("file_path")
    if not isinstance(file_path, str) or not file_path:
        msg = (
            f"Attempted to read LoRAs of node {graph.label(node_name)} in workflow '{graph.path}'. "
            f"Failed because Load LoRA node {graph.label(source)} has no file selected."
        )
        raise WorkflowExtractionError(msg)
    raw_lora = {
        # As in Load LoRA, which emits the absolute path.
        "path": str(Path(_expand_component_path(file_path)).absolute()),
        "weight": values.get("weight", 1.0),
        "trigger_phrase": values.get("trigger_phrase") or None,
    }
    try:
        return LoraSpec.from_raw(raw_lora)
    except (TypeError, ValueError) as error:
        msg = f"Attempted to read LoRAs of node {graph.label(node_name)} in workflow '{graph.path}'. Failed because {error}"
        raise WorkflowExtractionError(msg) from error


def _controlnet_models_feeding(graph: _WorkflowGraph, controlnet_builder_node: str) -> list[str]:
    """Follow the builder's `controlnets` inputs and return the selected ControlNet repository IDs."""
    entry_wires = [
        connection
        for connection in graph.connections
        if connection.target_node == controlnet_builder_node and connection.target_parameter.startswith("controlnets")
    ]
    sources: list[_Connection] = []
    for connection in entry_wires:
        sources.extend(
            _list_item_sources(
                graph,
                connection,
                list_node_types=frozenset({CONTROLNET_BUILDER_NODE_TYPE}),
                list_name="controlnets",
                visited=frozenset({controlnet_builder_node}),
            )
        )
    models: list[str] = []
    for connection in sources:
        source = connection.source_node
        source_type = graph.node_types.get(source, "")
        if source_type != "ControlNetNode":
            msg = (
                f"Attempted to read ControlNets of node {graph.label(controlnet_builder_node)} in workflow "
                f"'{graph.path}'. Failed because one of them comes from node {graph.label(source)} of type "
                f"'{source_type}', which is not a Load ControlNet node."
            )
            raise WorkflowExtractionError(msg)
        model = _settings(graph, source).get("controlnet_model")
        if not isinstance(model, str) or not model:
            msg = (
                f"Attempted to read ControlNets of node {graph.label(controlnet_builder_node)} in workflow "
                f"'{graph.path}'. Failed because Load ControlNet node {graph.label(source)} has no model selected."
            )
            raise WorkflowExtractionError(msg)
        models.append(_parse_model_selection(model).repo_id)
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
        source_connection = _component_source(graph, connection)
        # As in the builder node: an override port with nothing reaching it adds no override.
        if source_connection is None:
            continue
        source = source_connection.source_node
        source_type = graph.node_types.get(source, "")
        if source_type == "LoadComponent":
            values = _source_type_settings(
                graph, source, shared="component", groups=load_component_node._SOURCE_TYPE_PARAM_GROUPS
            )
            artifact = _model_component_from_values(values)
        elif source_type == "LoadSchedulerComponent":
            node = f"Load Scheduler node {graph.label(source)} in workflow '{graph.path}'"
            values = _source_type_settings(
                graph, source, shared="scheduler_class", groups=load_scheduler_component_node._SOURCE_TYPE_PARAM_GROUPS
            )
            artifact = _scheduler_component_from_values(values, node)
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


def _component_source(graph: _WorkflowGraph, connection: _Connection) -> _Connection | None:
    """Follow a wire into a `component_<slot>` port back to the node that loads the component.

    A builder's `component_<slot>` ports are inputs and outputs, and the engine hands on what is wired
    into them, so a wire from another builder is followed back through that builder's port. Return
    None when a port on the way has nothing wired into it.
    """
    visited: set[str] = set()
    connection = _through_reroutes(graph, connection)
    while graph.node_types.get(connection.source_node) == PIPELINE_BUILDER_NODE_TYPE and (
        connection.source_parameter.startswith("component_")
    ):
        builder = connection.source_node
        if builder in visited:
            msg = (
                f"Attempted to follow the component wires into node {graph.label(connection.target_node)} in "
                f"workflow '{graph.path}'. Failed because they loop back to node {graph.label(builder)}."
            )
            raise WorkflowExtractionError(msg)
        visited.add(builder)
        upstream = graph.incoming(builder, connection.source_parameter)
        if upstream is None:
            return None
        connection = _through_reroutes(graph, upstream)
    return connection


def _source_type_settings(
    graph: _WorkflowGraph, node_name: str, *, shared: str, groups: dict[str, tuple[str, ...]]
) -> dict[str, Any]:
    """Read a Load Component or Load Scheduler node's settings for its current `source_type` only.

    The node hides the settings of the other source types but keeps their wires and saved values, and
    never reads them, so neither does this.
    """
    source_type = _settings(graph, node_name, only=frozenset({"source_type"})).get("source_type")
    used = {shared, "source_type"}
    if isinstance(source_type, str):
        used.update(groups.get(source_type, ()))
    return _settings(graph, node_name, only=frozenset(used))


def _literal_value_table(path: Path, tree: ast.Module) -> dict[str, ast.expr]:
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "top_level_unique_values_dict" for target in node.targets)
    ]
    if len(assignments) != 1 or not isinstance(assignments[0].value, ast.Dict):
        msg = (
            f"Attempted to read workflow '{path}'. Failed because it does not have exactly one literal "
            "top_level_unique_values_dict."
        )
        raise WorkflowExtractionError(msg)

    table: dict[str, ast.expr] = {}
    for key_node, value_node in zip(assignments[0].value.keys, assignments[0].value.values, strict=True):
        if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
            msg = (
                f"Attempted to read workflow '{path}'. Failed because a key of its top_level_unique_values_dict "
                "is not a string literal."
            )
            raise WorkflowExtractionError(msg)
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
        msg = "its entry in the value table is not a literal value"
        raise _UnreadableValueError(msg) from error


def _resolve_literal_expression(node: ast.expr, values_table: dict[str, ast.expr]) -> Any:
    """Decode a saved value. Raises `_UnreadableValueError`, whose message says why it could not be read."""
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
            msg = "it refers to a table other than top_level_unique_values_dict"
            raise _UnreadableValueError(msg)
        key_node = node.slice
        if not isinstance(key_node, ast.Constant) or not isinstance(key_node.value, str):
            msg = "its value-table key is not a string literal"
            raise _UnreadableValueError(msg)
        value_node = values_table.get(key_node.value)
        if value_node is None:
            msg = f"its key '{key_node.value}' is not in the value table"
            raise _UnreadableValueError(msg)
        return _resolve_table_entry(value_node)

    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error:
        msg = "it is not a literal value"
        raise _UnreadableValueError(msg) from error


@dataclass(frozen=True)
class _NodeContextRegion:
    """The lines of one `with ...node(variable):` block, whose requests apply to that node."""

    first_line: int
    last_line: int
    node_name: str | None


def _node_context_regions(tree: ast.Module) -> list[_NodeContextRegion]:
    regions: list[_NodeContextRegion] = []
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
        node_var = None
        if isinstance(context.args[0], ast.Name):
            node_var = context.args[0].id
        regions.append(_NodeContextRegion(node.lineno, node.end_lineno or node.lineno, node_var))
    return regions


def _node_context_for_line(regions: list[_NodeContextRegion], line: int) -> str | None:
    matches = [region for region in regions if region.first_line <= line <= region.last_line]
    if not matches:
        return None
    return max(matches, key=lambda region: region.first_line).node_name


def _request_calls(tree: ast.Module, request_name: str) -> list[ast.Call]:
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and _request_name(node) == request_name]
    return sorted(calls, key=lambda call: (call.lineno, call.col_offset))


@dataclass(frozen=True)
class _SavedValues:
    # Decoded values, e.g. {"node0_name": {"width": 1024}}.
    values: dict[str, dict[str, Any]]
    # Why each other saved value could not be decoded, e.g. {"node0_name": {"width": "could not be read: ..."}}.
    unreadable: dict[str, dict[str, str]]


def _read_saved_values(tree: ast.Module, node_types: dict[str, str], values_table: dict[str, ast.expr]) -> _SavedValues:
    regions = _node_context_regions(tree)
    values: dict[str, dict[str, Any]] = {}
    unreadable: dict[str, dict[str, str]] = {}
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
            except _UnreadableValueError as error:
                # Recorded, not raised: most saved values are never used, so this matters only if this one is.
                values.get(node_name, {}).pop(parameter_name, None)
                unreadable.setdefault(node_name, {})[parameter_name] = f"could not be read: {error}"
                continue
            unreadable.get(node_name, {}).pop(parameter_name, None)
            values.setdefault(node_name, {})[parameter_name] = value
    return _SavedValues(values, unreadable)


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


def _created_nodes(tree: ast.Module) -> list[_CreatedNode]:
    nodes: list[_CreatedNode] = []
    for statement in ast.walk(tree):
        if not isinstance(statement, ast.Assign):
            continue
        created = _node_from_create_assignment(statement)
        if created is not None:
            nodes.append(created)
    return nodes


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
        folder_path = values.get("component_folder")
        if not isinstance(folder_path, str) or not folder_path:
            return None
        folder_path = str(Path(_expand_component_path(folder_path)).absolute())
        return artifact_class(
            load_id=_model_component_load_id(load_component_node._SOURCE_LOCAL_FOLDER, slot, path=folder_path),
            source_type=ComponentSourceType.LOCAL_DIR,
            component=slot,
            file_path=folder_path,
        )

    if source_type == "HuggingFace Repo":
        repo_id = values.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id.strip():
            return None
        revision = values.get("revision") or "main"
        subfolder = values.get("subfolder") or ""
        if not isinstance(revision, str) or not isinstance(subfolder, str):
            return None
        repo_id = repo_id.strip()
        revision = revision.strip()
        subfolder = subfolder.strip()
        return artifact_class(
            load_id=_model_component_load_id(
                load_component_node._SOURCE_HF_REPO, slot, repo_id=repo_id, revision=revision, subfolder=subfolder
            ),
            source_type=ComponentSourceType.HF_REPO,
            component=slot,
            repo_ref=HFRepoRef(repo_id=repo_id, revision=revision, subfolder=subfolder),
        )

    if source_type == "Single File" and kind != "tokenizer":
        file_path = values.get("file_path")
        if not isinstance(file_path, str) or not file_path:
            return None
        config_source = values.get("config")
        if not isinstance(config_source, str) or not config_source:
            config_source = None
        file_path = str(Path(_expand_component_path(file_path)).absolute())
        if config_source is not None:
            config_source = _expand_component_path(config_source)
        return artifact_class(
            load_id=_model_component_load_id(
                load_component_node._SOURCE_SINGLE_FILE, slot, path=file_path, config_source=config_source or ""
            ),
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
        raw_config = values.get("scheduler_config")
        config: dict[str, Any] | None = None
        # As in the node: a connected JSON Input or dictionary node delivers a dict, not JSON text.
        if isinstance(raw_config, dict):
            config = raw_config
        elif isinstance(raw_config, str) and raw_config:
            try:
                config = json.loads(raw_config)
            except json.JSONDecodeError as error:
                msg = f"Attempted to read {node}. Failed because its scheduler_config is not valid JSON: {error}"
                raise WorkflowExtractionError(msg) from error
            if not isinstance(config, dict):
                msg = f"Attempted to read {node}. Failed because its scheduler_config is not a JSON object."
                raise WorkflowExtractionError(msg)
        # As in the node: an empty config is hashed as `{}` and stored as no config.
        text_config = json.dumps(config or {}, sort_keys=True)
        if not config:
            config = None
        return SchedulerComponentArtifact(
            load_id=_scheduler_load_id(
                load_scheduler_component_node._SOURCE_TEXT_CONFIG, scheduler_class, text_config=text_config
            ),
            source_type=ComponentSourceType.RAW_CONFIG,
            component="scheduler",
            scheduler_class=scheduler_class,
            text_config=config,
        )

    if source_type == "HuggingFace Repo":
        repo_id = values.get("repo_id")
        if not isinstance(repo_id, str) or not repo_id.strip():
            return None
        revision = values.get("revision") or "main"
        subfolder = values.get("subfolder") or "scheduler"
        if not isinstance(revision, str) or not isinstance(subfolder, str):
            return None
        repo_id = repo_id.strip()
        revision = revision.strip()
        subfolder = subfolder.strip()
        return SchedulerComponentArtifact(
            load_id=_scheduler_load_id(
                load_scheduler_component_node._SOURCE_HF_REPO,
                scheduler_class,
                repo_id=repo_id,
                revision=revision,
                subfolder=subfolder,
            ),
            source_type=ComponentSourceType.HF_REPO,
            component="scheduler",
            scheduler_class=scheduler_class,
            repo_ref=HFRepoRef(repo_id=repo_id, revision=revision, subfolder=subfolder),
        )

    if source_type == "Local Path":
        config_path = values.get("config")
        if not isinstance(config_path, str) or not config_path:
            return None
        config_path = str(Path(_expand_component_path(config_path)).absolute())
        return SchedulerComponentArtifact(
            load_id=_scheduler_load_id(
                load_scheduler_component_node._SOURCE_LOCAL_PATH, scheduler_class, config_source=config_path
            ),
            source_type=ComponentSourceType.LOCAL_DIR,
            component="scheduler",
            scheduler_class=scheduler_class,
            config_source=config_path,
        )
    return None


def _model_component_load_id(
    source_type: str,
    slot: str,
    *,
    path: str = "",
    config_source: str = "",
    repo_id: str = "",
    revision: str = "",
    subfolder: str = "",
) -> str:
    """The ID Load Component gives this component, computed by the node's own function."""
    return load_component_node._compute_load_id(
        source_type=source_type,
        component=slot,
        path=path,
        config_source=config_source,
        repo_id=repo_id,
        revision=revision,
        subfolder=subfolder,
    )


def _scheduler_load_id(
    source_type: str,
    scheduler_class: str,
    *,
    config_source: str = "",
    repo_id: str = "",
    revision: str = "",
    subfolder: str = "",
    text_config: str = "",
) -> str:
    """The ID Load Scheduler gives this scheduler, computed by the node's own function."""
    return load_scheduler_component_node._compute_load_id(
        source_type=source_type,
        scheduler_class=scheduler_class,
        config_source=config_source,
        repo_id=repo_id,
        revision=revision,
        subfolder=subfolder,
        text_config=text_config,
    )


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


def _artifact_from_builder_settings(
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
    all_overridden = bool(
        parameters_class.supports_build_from_overrides_only() and slots and set(slots) <= set(component_overrides)
    )
    model: str | None = None
    if not all_overridden:
        if not isinstance(model_value, str) or not model_value:
            msg = (
                f"Attempted to read {builder}. Failed because no model is selected and not every component "
                "is overridden."
            )
            raise WorkflowExtractionError(msg)
        model = model_value
    return _build_artifact(parameters_class, provider_value, values, component_overrides, model)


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


@dataclass(frozen=True)
class _ModelSelection:
    repo_id: str
    # The snapshot a selection such as "org/model (<40-character commit>)" pins; None when it names the repo alone.
    revision: str | None


def _parse_model_selection(value: str) -> _ModelSelection:
    match = re.fullmatch(r"(.+?) \(([a-f0-9]{40})\)", value)
    if match is None:
        return _ModelSelection(value, None)
    return _ModelSelection(match.group(1), match.group(2))


def _build_artifact(
    parameters_class: type,
    provider: str,
    values: dict[str, Any],
    component_overrides: dict[str, Any],
    model: str | None,
) -> DiffusionPipelineArtifact:
    """Describe the pipeline the way the builder node does.

    `model` is None when every component is overridden and the pipeline is built from the overrides alone.
    """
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
    # A quantized override (GGUF) marks the whole pipeline pre-quantized and rules out layerwise
    # casting, exactly as the builder node decides it.
    override_is_quantized = any(artifact.is_quantized for artifact in component_overrides.values())

    if model is None:
        # As in the builder node: the selected model stays in the identity even though it is not loaded.
        config_kwargs: dict[str, Any] = parameters_class.config_kwargs(values.get("model"))
        build_data: dict[str, Any] = {"_component_overrides": component_overrides, "_all_overrides": True}
        is_prequantized = override_is_quantized
        supports_layerwise_casting = not override_is_quantized
    else:
        selection = _parse_model_selection(model)
        revision = selection.revision or _cached_revision(selection.repo_id) or "main"
        config_kwargs = parameters_class.config_kwargs(model)
        build_data = parameters_class.build_data(selection.repo_id, revision)
        if component_overrides:
            build_data = {**build_data, "_component_overrides": component_overrides}
        is_prequantized = parameters_class.is_prequantized_repo(selection.repo_id) or override_is_quantized
        supports_layerwise_casting = parameters_class.supports_layerwise_casting() and not override_is_quantized
    config_kwargs["provider"] = provider
    for slot, artifact in component_overrides.items():
        config_kwargs[f"component_override_{slot}"] = artifact.load_id

    pipeline_name = parameters_class.pipeline_name()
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
        is_prequantized=is_prequantized,
        supports_layerwise_casting=supports_layerwise_casting,
        requires_device_map=parameters_class.requires_device_map(),
    )


@dataclass(frozen=True)
class _TargetIdentity:
    """What makes two targets the same estimate."""

    pipeline_name: str
    config_hash: str | None
    # The Apply Runtime LoRA steps as JSON text. They do not change the config hash, so they are named here.
    runtime_lora_steps: str
    width: int | None
    height: int | None
    num_frames: int | None


def _deduplicate_targets(targets: list[WorkflowEstimateTarget]) -> list[WorkflowEstimateTarget]:
    unique: dict[_TargetIdentity, WorkflowEstimateTarget] = {}
    for target in targets:
        runtime_steps = [step.metadata for step in target.artifact.runtime_adapter_steps()]
        identity = _TargetIdentity(
            pipeline_name=target.artifact.pipeline_name,
            config_hash=target.artifact.config_hash,
            runtime_lora_steps=json.dumps(runtime_steps, sort_keys=True),
            width=target.dimensions.width,
            height=target.dimensions.height,
            num_frames=target.dimensions.num_frames,
        )
        unique.setdefault(identity, target)
    return list(unique.values())
