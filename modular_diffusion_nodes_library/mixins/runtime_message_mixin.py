from griptape_nodes.exe_types.elements.node_messages import NodeMessagePayload, NodeMessageResult
from griptape_nodes.retained_mode.events.node_events import SendNodeMessageRequest
from griptape_nodes.retained_mode.griptape_nodes import GriptapeNodes

RUNTIME_MESSAGE_TYPE = "runtime_message"


class RuntimeMessageMixin:
    """Shows a message the host node sets while running, including when it ran in a worker.

    Checks that need execution-time state (such as a built pipeline) run in
    `validate_in_execution_environment` or `process`, which may be a worker process. A worker's changes
    to its copy of a `ParameterMessage` stay in the worker, so `_report_runtime_message` sends the
    message to the node by name; on a worker that request is forwarded to the orchestrator, whose copy
    is the one the editor shows.

    Requires the host class to define `_runtime_message` as a `ParameterMessage` and inherit from BaseNode.
    """

    def _set_runtime_message(self, message_str: str | None) -> None:
        if message_str:
            self._runtime_message.value = message_str  # type: ignore[attr-defined]
            self._runtime_message.hide = False  # type: ignore[attr-defined]
        else:
            self._runtime_message.value = ""  # type: ignore[attr-defined]
            self._runtime_message.hide = True  # type: ignore[attr-defined]

    def _report_runtime_message(self) -> None:
        GriptapeNodes.handle_request(
            SendNodeMessageRequest(
                node_name=self.name,  # type: ignore[attr-defined]
                message_type=RUNTIME_MESSAGE_TYPE,
                message=NodeMessagePayload(data=self._runtime_message.value),  # type: ignore[attr-defined]
            )
        )

    def on_node_message_received(
        self,
        optional_element_name: str | None,
        message_type: str,
        message: NodeMessagePayload | None,
    ) -> NodeMessageResult:
        if optional_element_name is None and message_type == RUNTIME_MESSAGE_TYPE:
            data = message.data if message is not None else None
            self._set_runtime_message(data if isinstance(data, str) else None)
            return NodeMessageResult(
                success=True,
                details="Updated runtime message.",
                altered_workflow_state=False,
            )
        return super().on_node_message_received(optional_element_name, message_type, message)  # type: ignore[misc]
