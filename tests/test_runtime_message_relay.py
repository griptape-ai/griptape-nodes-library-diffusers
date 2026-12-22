"""A size warning found by the execution-environment check reaches the orchestrator's copy of the node.

The check runs where the pipeline is, which may be a worker. The editor shows the orchestrator's copy,
so the worker's result has to travel there as a node message rather than as a change to its own copy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from griptape.artifacts import ImageUrlArtifact
from griptape_nodes.app.worker_routing import LOCAL_ONLY_REQUEST_TYPES
from griptape_nodes.retained_mode.events.node_events import SendNodeMessageRequest
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

from modular_diffusion_nodes_library.nodes.noise_latent_node import NoiseLatentNode
from modular_diffusion_nodes_library.nodes.vae_encoder import VaeEncodeNode
from modular_diffusion_nodes_library.nodes.vae_mask_encoder import VaeMaskEncodeNode

if TYPE_CHECKING:
    from griptape_nodes.exe_types.node_types import BaseNode
    from griptape_nodes.retained_mode.events.base_events import RequestPayload

WARNING = "Height 1000 is not a multiple of 16; it will be resized to 992."

NODE_CLASSES = [NoiseLatentNode, VaeEncodeNode, VaeMaskEncodeNode]


def _run_check_in_worker(node_class: type[BaseNode], message: str | None, *, shown: str | None = None) -> BaseNode:
    """Run `validate_in_execution_environment` on a worker copy; return the orchestrator copy.

    `shown` is the warning the orchestrator's copy displays beforehand.
    """
    orchestrator_node = node_class(name="node")
    orchestrator_node._set_runtime_message(shown)  # type: ignore[attr-defined]
    worker_node = node_class(name="node")
    worker_node.parameter_values["input_image"] = ImageUrlArtifact("https://example.com/image.png")

    def check(self, *, build_if_needed: bool = False):  # noqa: ARG001
        self._set_runtime_message(message)

    handle_request = GriptapeNodes.handle_request

    def deliver(request: RequestPayload):
        if not isinstance(request, SendNodeMessageRequest):
            return handle_request(request)
        assert request.node_name == orchestrator_node.name
        return orchestrator_node.on_node_message_received(
            request.optional_element_name, request.message_type, request.message
        )

    with (
        patch.object(node_class, "_update_compatibility_message", check),
        patch.object(GriptapeNodes, "handle_request", side_effect=deliver),
    ):
        worker_node.validate_in_execution_environment()
    return orchestrator_node


def test_worker_forwards_node_messages_to_orchestrator() -> None:
    """A worker answers local-only requests itself, so the message would land on its own copy."""
    assert SendNodeMessageRequest not in LOCAL_ONLY_REQUEST_TYPES


@pytest.mark.parametrize("node_class", NODE_CLASSES)
def test_worker_warning_is_shown_on_orchestrator(node_class: type[BaseNode]) -> None:
    orchestrator_node = _run_check_in_worker(node_class, WARNING)

    assert orchestrator_node._runtime_message.value == WARNING  # type: ignore[attr-defined]
    assert orchestrator_node._runtime_message.hide is False  # type: ignore[attr-defined]


@pytest.mark.parametrize("node_class", NODE_CLASSES)
def test_worker_clearing_the_warning_clears_it_on_orchestrator(node_class: type[BaseNode]) -> None:
    orchestrator_node = _run_check_in_worker(node_class, None, shown=WARNING)

    assert orchestrator_node._runtime_message.value == ""  # type: ignore[attr-defined]
    assert orchestrator_node._runtime_message.hide is True  # type: ignore[attr-defined]


def test_other_message_types_fall_through_to_base_handler() -> None:
    node = NoiseLatentNode(name="noise")

    result = node.on_node_message_received(None, "something_else", None)

    assert result.success is False
