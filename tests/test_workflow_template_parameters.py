"""Every parameter name a shipped workflow script uses must exist on the node it targets.

The scripts in ``workflows/templates`` and ``preconfigured_workflows`` are generated Python that refers to
parameters by string: connection endpoints, ``SetParameterValueRequest`` and so on. Renaming a parameter in
node code does not touch those strings, and the engine reports the mismatch only when a user opens the
workflow, so nothing else in the suite would notice.

A name is accepted when the node declares it on construction, when the same script adds it to that node with
``AddParameterToNodeRequest`` (dynamic parameters), or when it is a ``ParameterList`` child.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "modular_diffusion_nodes_library"
SCRIPT_DIRECTORIES = ("workflows/templates", "preconfigured_workflows")
NODE_VARIABLE = re.compile(r"^node\d+_name$")
LIST_CHILD_MARKER = "_ParameterListUniqueParamID_"
ADDED_BY = {"AddParameterToNodeRequest"}


class ParameterUse(NamedTuple):
    path: Path
    line: int
    node_variable: str
    name: str
    adds_parameter: bool


def _string_value(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _node_variable(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Name) and NODE_VARIABLE.match(node.id):
        return node.id
    return None


def _scope_of(with_node: ast.With) -> str | None:
    for item in with_node.items:
        expression = item.context_expr
        if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Attribute):
            continue
        if expression.func.attr != "node" or not expression.args:
            continue
        variable = _node_variable(expression.args[0])
        if variable is not None:
            return variable
    return None


def _node_types(tree: ast.AST) -> dict[str, str]:
    node_types: dict[str, str] = {}
    for assignment in ast.walk(tree):
        if not isinstance(assignment, ast.Assign) or len(assignment.targets) != 1:
            continue
        target = assignment.targets[0]
        if not isinstance(target, ast.Name) or not NODE_VARIABLE.match(target.id):
            continue
        for call in ast.walk(assignment.value):
            if not isinstance(call, ast.Call):
                continue
            if not isinstance(call.func, ast.Name) or call.func.id != "CreateNodeRequest":
                continue
            node_type = _string_value(_keyword(call, "node_type"))
            if node_type is not None:
                node_types[target.id] = node_type
    return node_types


def _parameter_uses(path: Path, tree: ast.AST) -> list[ParameterUse]:
    uses: list[ParameterUse] = []

    def visit(node: ast.AST, scope: str | None) -> None:
        if isinstance(node, ast.With):
            scope = _scope_of(node) or scope

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            request = node.func.id
            if request == "CreateConnectionRequest":
                for side in ("source", "target"):
                    variable = _node_variable(_keyword(node, f"{side}_node_name"))
                    name = _string_value(_keyword(node, f"{side}_parameter_name"))
                    if variable is not None and name is not None:
                        uses.append(ParameterUse(path, node.lineno, variable, name, adds_parameter=False))
            else:
                name = _string_value(_keyword(node, "parameter_name"))
                variable = _node_variable(_keyword(node, "node_name")) or scope
                if name is not None and variable is not None:
                    uses.append(ParameterUse(path, node.lineno, variable, name, adds_parameter=request in ADDED_BY))

        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, None)
    return uses


def _library_node_classes() -> dict[str, type]:
    manifest = json.loads((ROOT / "griptape-nodes-library.json").read_text(encoding="utf-8"))
    classes: dict[str, type] = {}
    for entry in manifest["nodes"]:
        stem = Path(entry["file_path"]).stem
        module = importlib.import_module(f"{PACKAGE}.nodes.{stem}")
        classes[entry["class_name"]] = getattr(module, entry["class_name"])
    return classes


def _declared_names(node_class: type) -> set[str]:
    node = node_class(name=f"{node_class.__name__} 1", metadata={"library": "check"})
    return {parameter.name for parameter in node.parameters}


def _script_paths() -> list[Path]:
    paths: list[Path] = []
    for directory in SCRIPT_DIRECTORIES:
        paths.extend(sorted((ROOT / directory).glob("*.py")))
    return paths


def test_template_parameter_names_exist_on_their_nodes() -> None:
    node_classes = _library_node_classes()
    declared_by_type: dict[str, set[str]] = {}
    problems: list[str] = []

    for path in _script_paths():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        node_types = _node_types(tree)
        uses = _parameter_uses(path, tree)

        added: dict[str, set[str]] = {}
        for use in uses:
            if use.adds_parameter:
                added.setdefault(use.node_variable, set()).add(use.name)

        for use in uses:
            node_type = node_types.get(use.node_variable)
            if node_type not in node_classes:
                continue
            if node_type not in declared_by_type:
                declared_by_type[node_type] = _declared_names(node_classes[node_type])

            base_name = use.name.split(LIST_CHILD_MARKER)[0]
            known = declared_by_type[node_type] | added.get(use.node_variable, set())
            if use.name in known or base_name in known:
                continue
            relative = use.path.relative_to(ROOT).as_posix()
            problems.append(f"{relative}:{use.line} {node_type} has no parameter '{use.name}'")

    assert not problems, (
        "Attempted to check workflow scripts against node parameters. Failed because these names do not exist "
        "on their node, so the workflow would load with missing parameters or connections:\n" + "\n".join(problems)
    )


@pytest.mark.parametrize("directory", SCRIPT_DIRECTORIES)
def test_script_directories_have_scripts(directory: str) -> None:
    assert list((ROOT / directory).glob("*.py")), f"Attempted to read {directory}. Failed because it has no scripts."
