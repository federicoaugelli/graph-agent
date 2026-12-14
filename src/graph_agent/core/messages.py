from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

INTERRUPTED_TOOL_RESULT = (
    "Tool call was not executed: the previous run was interrupted before producing a "
    "result. Treat this as a failure and do not assume the action happened."
)


def context_message(key: str, text: str) -> HumanMessage:
    """Let LangGraph's add_messages replace a context snapshot without elevating its role."""
    return HumanMessage(content=text, id=f"context:{key}")


def is_context_message(message: BaseMessage) -> bool:
    return isinstance(message, HumanMessage) and (message.id or "").startswith("context:")


def repair_tool_call_pairs(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Make a message history valid for OpenAI-compatible backends.

    An assistant message carrying ``tool_calls`` must be followed by one ``tool``
    message per ``tool_call_id``. A run can leave the checkpoint with a dangling
    assistant tool-call message (iteration limit, cancelled run, abandoned
    approval, crash); the API then rejects every later turn with HTTP 400. Missing
    results are filled with a synthetic ``ToolMessage`` and orphan ``ToolMessage``
    (no matching call) are dropped.
    """
    repaired: list[BaseMessage] = []
    pending: list[str] = []

    def flush() -> None:
        for call_id in pending:
            repaired.append(ToolMessage(content=INTERRUPTED_TOOL_RESULT, tool_call_id=call_id))
        pending.clear()

    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            flush()
            repaired.append(message)
            pending.extend(str(call["id"]) for call in message.tool_calls)
        elif isinstance(message, ToolMessage):
            call_id = str(message.tool_call_id)
            if call_id in pending:
                pending.remove(call_id)
                repaired.append(message)
        else:
            flush()
            repaired.append(message)

    flush()
    return repaired


def messages_for_model(messages: list[BaseMessage]) -> list[BaseMessage]:
    result: list[BaseMessage] = []
    images: list[dict[str, Any]] = []
    for message in repair_tool_call_pairs(messages):
        if not isinstance(message, ToolMessage) and images:
            result.append(_image_message(images))
            images = []
        result.append(message)
        if isinstance(message, ToolMessage) and isinstance(message.artifact, dict):
            images.extend(message.artifact.get("images", []))
    if images:
        result.append(_image_message(images))
    return result


def _image_message(images: list[dict[str, Any]]) -> HumanMessage:
    return HumanMessage(
        content=[
            {"type": "text", "text": "Images returned by the preceding tool calls:"},
            *images,
        ]
    )
