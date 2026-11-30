"""Pin the node and parameter names the Estimate Workflow Memory reader looks up to the real nodes.

The reader never runs a workflow, so it finds nodes and their settings by name. If a node class or a
parameter were renamed, it would read nothing and still return an estimate. These tests build each
node the reader names and check every parameter it looks up on that node is there.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from modular_diffusion_nodes_library.tools import workflow_extraction

LIBRARY_ROOT = Path(__file__).parents[1]
# Nodes of the engine's own library. This repository cannot build them, so they are only listed.
ENGINE_NODE_TYPES = frozenset({*workflow_extraction.VALUE_NODE_PARAMETERS, workflow_extraction.REROUTE_NODE_TYPE})
# Names the reader looks up that are written out in its functions rather than held in a table.
NAMES_IN_READER_FUNCTIONS = [
    {workflow_extraction.CONTROLNET_BUILDER_NODE_TYPE: "pipeline"},
    {workflow_extraction.CONTROLNET_BUILDER_NODE_TYPE: "control_nets"},
    {workflow_extraction.LORA_ACTIVATION_NODE_TYPE: "pipeline"},
    dict.fromkeys(workflow_extraction.LORA_LIST_NODE_TYPES, "loras"),
]


def _library_node_modules() -> dict[str, str]:
    library = json.loads((LIBRARY_ROOT / "griptape-nodes-library.json").read_text(encoding="utf-8"))
    return {
        entry["class_name"]: entry["file_path"].removeprefix("./").removesuffix(".py").replace("/", ".")
        for entry in library["nodes"]
    }


def _reader_names() -> dict[str, set[str]]:
    """Every parameter name the reader looks up, by node type."""
    names: dict[str, set[str]] = {node_type: set() for node_type in workflow_extraction.NOISE_NODE_TYPES}
    for node_type, parameters in workflow_extraction._READ_PARAMETERS.items():
        names.setdefault(node_type, set()).update(parameters)
    tables = [
        workflow_extraction.TARGET_LATENT_INPUTS,
        workflow_extraction.PIPELINE_PASS_THROUGH_INPUTS,
        workflow_extraction.LATENT_PASS_THROUGH_INPUTS,
        *NAMES_IN_READER_FUNCTIONS,
    ]
    for table in tables:
        for node_type, parameter in table.items():
            names.setdefault(node_type, set()).add(parameter)
    return names


def _library_node_types() -> list[str]:
    return sorted(set(_reader_names()) - ENGINE_NODE_TYPES)


def _build_node(node_type: str) -> Any:
    module = importlib.import_module(_library_node_modules()[node_type])
    node = getattr(module, node_type)(name=node_type)
    if node_type == workflow_extraction.PIPELINE_BUILDER_NODE_TYPE:
        # The builder adds its model and pipeline type inputs once a provider is chosen.
        node.set_parameter_value("provider", "Flux")
    return node


def test_every_node_type_the_reader_names_is_in_the_library() -> None:
    assert sorted(set(_library_node_types()) - set(_library_node_modules())) == []


@pytest.mark.parametrize("node_type", _library_node_types())
def test_every_parameter_the_reader_looks_up_is_on_the_node(node_type: str) -> None:
    node = _build_node(node_type)

    parameter_names = {parameter.name for parameter in node.parameters}
    assert sorted(_reader_names()[node_type] - parameter_names) == []
